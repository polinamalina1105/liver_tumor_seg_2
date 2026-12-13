"""Temporary drafts + named saved studies. Run uvicorn with --workers 1 only."""

import io, os, re, time, json, uuid, sqlite3, threading, shutil, zipfile, logging
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
import numpy as np
import SimpleITK as sitk
import pydicom
import torch
from ensemble_backend import load_ensembles, ENSEMBLES
from fastapi import FastAPI, UploadFile, File, Form, Header, HTTPException
from fastapi.responses import Response

BASE = Path(__file__).resolve().parent
DATA = Path(os.getenv("DATA_DIR", str(BASE / "data"))).resolve()
TEMP = Path(os.getenv("TEMP_DIR", str(DATA.with_name(DATA.name + "_temp")))).resolve()
if DATA == TEMP or DATA in TEMP.parents or TEMP in DATA.parents:
    raise RuntimeError(
        "DATA_DIR и TEMP_DIR должны быть разными соседними хранилищами, не вложенными друг в друга."
    )
DRAFTS = TEMP / "drafts"
RESULTS = TEMP / "results"
for path in (DATA, DRAFTS, RESULTS):
    path.mkdir(parents=True, exist_ok=True)
WEIGHTS = Path(os.getenv("WEIGHTS_DIR", str(BASE / "weights"))).resolve()
BATCH = int(os.getenv("INFER_BATCH", "4"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_BYTES = int(os.getenv("MAX_UPLOAD_MB", "2048")) * 1024 * 1024
TTL = max(60, float(os.getenv("DRAFT_TTL_HOURS", "24")) * 3600)
CLEAN_INTERVAL = max(10, float(os.getenv("TEMP_CLEAN_INTERVAL_SECONDS", "600")))
POOL = ThreadPoolExecutor(max_workers=1)
MESH_POOL = ThreadPoolExecutor(max_workers=1)  # фоновая сборка 3D, не мешает инференсу
MESH_LOCK = threading.Lock()
MAX_LESIONS = 100
LOCK = threading.RLock()
JOBS = {}
ENGINE = None
MODEL_ERROR = None
STOP = threading.Event()
LOG = logging.getLogger("liver.storage")
MODEL_NAMES = {k: v["name"] for k, v in ENSEMBLES.items()}
ENGINES = {}


@contextmanager
def db():
    connection = sqlite3.connect(DATA / "studies.sqlite", timeout=30)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


with db() as connection:
    connection.execute(
        'CREATE TABLE IF NOT EXISTS studies (id TEXT PRIMARY KEY, name TEXT, metadata TEXT, saved INTEGER DEFAULT 0, revision INTEGER DEFAULT 0, report TEXT DEFAULT "", metrics TEXT, model TEXT, updated TEXT)'
    )
    columns = {r["name"] for r in connection.execute("PRAGMA table_info(studies)")}
    if "storage_name" not in columns:
        connection.execute("ALTER TABLE studies ADD COLUMN storage_name TEXT")
    if "original_name" not in columns:
        connection.execute("ALTER TABLE studies ADD COLUMN original_name TEXT")
    if "series" not in columns:
        connection.execute("ALTER TABLE studies ADD COLUMN series TEXT")
    connection.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS unique_storage_name ON studies(storage_name COLLATE NOCASE) WHERE storage_name IS NOT NULL"
    )


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def validate_id(value):
    if not re.fullmatch(r"[a-f0-9]{32}", value or ""):
        raise HTTPException(400, "Некорректный идентификатор")
    return value


def session_id(value):
    if not re.fullmatch(r"[a-f0-9]{32}", value or ""):
        raise HTTPException(
            400, "Требуется обновлённый клиент: отсутствует X-Client-Session"
        )
    return value


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".new")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def saved_row(sid):
    validate_id(sid)
    with db() as connection:
        r = connection.execute("SELECT * FROM studies WHERE id=?", (sid,)).fetchone()
    return dict(r) if r else None


def child_path(root, name):
    p = (root / name).resolve()
    if p.parent != root.resolve():
        raise HTTPException(400, "Недопустимый путь")
    return p


RESERVED_NAMES = (
    {"image", "automatic", "draft", "result", "mask", "pending_mask", "previous_mask"}
    | {x.lower() for x in ("CON", "PRN", "AUX", "NUL")}
    | {f"{p}{i}".lower() for p in ("COM", "LPT") for i in range(1, 10)}
)


def series_name(raw, filename):
    n = (raw or "").strip()
    if not n:
        n = Path(filename).name
        for suffix in (".nii.gz", ".nii", ".zip"):
            if n.lower().endswith(suffix):
                n = n[: -len(suffix)]
                break
    n = re.sub(r"[^A-Za-z0-9_-]+", "_", n).strip("_-")[:64]
    if not n:
        return "ct_series"
    return n + "_ct" if n.lower() in RESERVED_NAMES else n


def image_file(path, r):
    return path / f'{r["series"]}.nii.gz'


def mask_file(path, r, rev=None):
    # mask_<серия>_0 – эталон с устройства; _1, _2, ... – сохранённые версии
    return (
        path / f'mask_{r["series"]}_{int(r["revision"] if rev is None else rev)}.nii.gz'
    )


def mesh_file(path, r, rev=None):
    # mesh_<серия>_<N> лежит рядом с mask_<серия>_<N> и имеет тот же номер версии
    return path / f'mesh_{r["series"]}_{int(r["revision"] if rev is None else rev)}.npz'


def mesh_bytes(mask, spacing):
    """3D-сетки печени и каждого очага отдельно + объёмы очагов. None, если маска пуста."""
    import pyvista as pv

    idx = np.argwhere(mask > 0)
    if not len(idx):
        return None
    sx, sy, sz = (float(v) for v in spacing)
    Grid = getattr(pv, "ImageData", None) or pv.UniformGrid

    def surface(binary, lo):
        vol = np.pad(binary, 1).transpose(2, 1, 0).astype(np.float32)
        origin = ((lo[2] - 1) * sx, (lo[1] - 1) * sy, (lo[0] - 1) * sz)
        grid = Grid(dimensions=vol.shape, spacing=(sx, sy, sz), origin=origin)
        grid.point_data["v"] = vol.ravel(order="F")
        mesh = grid.contour([0.5], scalars="v").triangulate()
        if mesh.n_points:
            mesh = mesh.smooth(n_iter=30)
        pts = np.asarray(mesh.points, np.float32)
        faces = np.asarray(mesh.faces, np.int64).reshape(-1, 4)[:, 1:].astype(np.int32)
        return pts, faces

    lo = np.maximum(idx.min(0) - 2, 0)
    hi = idx.max(0) + 3
    out = {"spacing": np.array([sx, sy, sz], np.float32)}
    out["liver_pts"], out["liver_faces"] = surface(
        mask[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] > 0, lo
    )
    vols, zr = [], []
    tumor = mask == 2
    if tumor.any():
        labels = sitk.GetArrayFromImage(
            sitk.RelabelComponent(
                sitk.ConnectedComponent(sitk.GetImageFromArray(tumor.astype(np.uint8)), True)
            )
        )  # метки отсортированы по размеру: 1 – самый большой очаг
        voxel = sx * sy * sz / 1000
        for k in range(1, min(int(labels.max()), MAX_LESIONS) + 1):
            sel = labels == k
            p = np.argwhere(sel)
            l0 = np.maximum(p.min(0) - 1, 0)
            h0 = p.max(0) + 2
            sub = sel[l0[0] : h0[0], l0[1] : h0[1], l0[2] : h0[2]]
            n = len(vols)
            out[f"l{n}_pts"], out[f"l{n}_faces"] = surface(sub, l0)
            vols.append(int(p.shape[0]) * voxel)
            zr.append((int(p[:, 0].min()), int(p[:, 0].max())))
    out["vol"] = np.array(vols, np.float32)
    out["zrange"] = np.array(zr, np.int32).reshape(-1, 2)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **out)
    return buffer.getvalue()


def build_mesh_cached(sid, rev=None):
    """Строит и кладёт на диск mesh_<серия>_<N>.npz. Тяжёлый расчёт – вне главного LOCK."""
    with LOCK:
        r, path, _ = lookup(sid)
        rev = int(r["revision"]) if rev is None else rev
        out, src = mesh_file(path, r, rev), mask_file(path, r, rev)
        if out.exists():
            return out
        if not src.exists():
            return None
        img = sitk.ReadImage(str(src))
        mask = sitk.GetArrayFromImage(img).astype(np.uint8)
        spacing = img.GetSpacing()
    with MESH_LOCK:
        with LOCK:  # возможно, пока ждали очередь, сетку уже построили
            r, path, _ = lookup(sid)
            if mesh_file(path, r, rev).exists():
                return mesh_file(path, r, rev)
        data = mesh_bytes(mask, spacing)
    if data is None:
        return None
    with LOCK:  # папка могла переехать (первое сохранение) – путь берём заново
        r, path, _ = lookup(sid)
        out = mesh_file(path, r, rev)
        if not out.parent.exists():
            return None
        tmp = out.with_name(out.name + ".new")
        tmp.write_bytes(data)
        os.replace(tmp, out)
    return out


def mesh_job(sid, rev):
    try:
        build_mesh_cached(sid, rev)
    except Exception:
        LOG.exception("Не удалось заранее построить 3D для %s", sid)


def read_upload_mask(upload, image, dest, sname):
    # Маска рядом с КТ необязательна: любая проблема = молча грузим КТ без маски.
    tmp = dest / (
        "mask_in"
        + (".nii.gz" if (upload.filename or "").lower().endswith(".gz") else ".nii")
    )
    try:
        count = 0
        with tmp.open("wb") as out:
            while chunk := upload.file.read(1024 * 1024):
                count += len(chunk)
                if count > MAX_BYTES:
                    return
                out.write(chunk)
        a = sitk.GetArrayFromImage(sitk.ReadImage(str(tmp)))
        if a.shape == tuple(reversed(image.GetSize())) and np.isin(a, [0, 1, 2]).all():
            m = sitk.GetImageFromArray(a.astype(np.uint8))
            m.CopyInformation(image)
            sitk.WriteImage(m, str(dest / f"mask_{sname}_0.nii.gz"))
    except Exception:
        LOG.info("Маска рядом с КТ проигнорирована")
    finally:
        tmp.unlink(missing_ok=True)


def lookup(sid, owner=None):
    validate_id(sid)
    r = saved_row(sid)
    if r:
        # Legacy records stay intact; their files still live under data/<id>.
        return r, child_path(DATA, r.get("storage_name") or sid), False
    path = DRAFTS / sid
    manifest = path / "draft.json"
    if not manifest.exists():
        raise HTTPException(404, "Черновик не найден или срок хранения истёк")
    r = json.loads(manifest.read_text(encoding="utf-8"))
    if owner is not None and r["owner"] != owner:
        raise HTTPException(403, "Черновик принадлежит другому сеансу")
    return r, path, True


def active(sid, owner=None):
    return any(
        j["study_id"] == sid
        and j["status"] in ("queued", "running")
        and (owner is None or j["owner"] == owner)
        for j in JOBS.values()
    )


def touch_draft(path, record, force=False):
    if force or time.time() - record.get("last_seen", 0) > 60:
        record["last_seen"] = time.time()
        atomic_json(path / "draft.json", record)


def result_path(owner, sid):
    return RESULTS / owner / sid


def touch_session(owner):
    with LOCK:
        for manifest in DRAFTS.glob("*/draft.json"):
            try:
                r = json.loads(manifest.read_text(encoding="utf-8"))
                if r["owner"] == owner:
                    touch_draft(manifest.parent, r)
            except (OSError, ValueError, KeyError):
                LOG.exception("Не удалось продлить черновик %s", manifest)
        for manifest in (RESULTS / owner).glob("*/result.json"):
            try:
                r = json.loads(manifest.read_text(encoding="utf-8"))
                if time.time() - r.get("last_seen", 0) > 60:
                    r["last_seen"] = time.time()
                    atomic_json(manifest, r)
            except (OSError, ValueError):
                LOG.exception("Не удалось продлить результат %s", manifest)


def validate_folder_name(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name or ""):
        raise HTTPException(
            400,
            "Название: 1–64 символа, латинские буквы, цифры, _ и -. Первый символ — буква или цифра.",
        )
    reserved = {"CON", "PRN", "AUX", "NUL"} | {
        f"{p}{i}" for p in ("COM", "LPT") for i in range(1, 10)
    }
    if name.upper() in reserved:
        raise HTTPException(400, "Это имя зарезервировано Windows")
    return name


def check_name_available(name):
    name = validate_folder_name(name)
    if any(p.name.casefold() == name.casefold() for p in DATA.iterdir()):
        raise HTTPException(409, "Такое имя папки уже занято. Введите другое.")
    with db() as connection:
        if connection.execute(
            "SELECT 1 FROM studies WHERE storage_name=? COLLATE NOCASE", (name,)
        ).fetchone():
            raise HTTPException(409, "Это название уже используется")
    return name


def metrics(mask, spacing):
    voxel = float(np.prod(spacing)) / 1000
    healthy = int(np.count_nonzero(mask == 1)) * voxel
    tumor = int(np.count_nonzero(mask == 2)) * voxel
    total = healthy + tumor
    return dict(
        healthy=healthy,
        total=total,
        tumor=tumor,
        percent=100 * tumor / total if total else None,
    )


def recover_interrupted_first_saves():
    # A moved draft is recoverable if a crash happened before the SQLite commit.
    with LOCK:
        for manifest in DATA.glob("*/draft.json"):
            try:
                r = json.loads(manifest.read_text(encoding="utf-8"))
                sid = validate_id(r["id"])
                existing = saved_row(sid)
                if existing and existing["saved"]:
                    manifest.unlink()
                elif existing is None:
                    target = DRAFTS / sid
                    if not target.exists():
                        os.replace(manifest.parent, target)
                        LOG.warning("Восстановлен незавершённый черновик %s", sid)
            except Exception:
                LOG.exception(
                    "Не удалось восстановить %s; оставлено без удаления", manifest
                )


def cleanup_expired():
    cutoff = time.time() - TTL
    with LOCK:
        for manifest in list(DRAFTS.glob("*/draft.json")) + list(
            RESULTS.glob("*/*/result.json")
        ):
            try:
                r = json.loads(manifest.read_text(encoding="utf-8"))
                sid = r["id"]
                owner = r["owner"]
                if r.get("last_seen", time.time()) < cutoff and not active(sid, owner):
                    # Never remove a folder that has already been adopted as saved data.
                    shutil.rmtree(manifest.parent)
                    LOG.info("Удалён просроченный временный объект %s", manifest.parent)
            except Exception:
                LOG.exception("Ошибка очистки %s", manifest)
        # Failed/interrupted uploads without a ready manifest.
        for path in DRAFTS.iterdir():
            if (
                path.is_dir()
                and not (path / "draft.json").exists()
                and path.stat().st_mtime < cutoff
                and not active(path.name)
            ):
                shutil.rmtree(path, ignore_errors=True)
        for jid in list(JOBS):
            j = JOBS[jid]
            if (
                j["status"] in ("done", "error")
                and j.get("finished", time.time()) < cutoff
            ):
                JOBS.pop(jid, None)


def cleanup_loop():
    while not STOP.wait(CLEAN_INTERVAL):
        cleanup_expired()


def validate_image(image):
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Нужно скалярное 3D-изображение")
    sp = np.array(image.GetSpacing())
    d = np.array(image.GetDirection()).reshape(3, 3)
    if not np.all(np.isfinite(sp)) or np.any(sp <= 0):
        raise ValueError("Некорректный spacing")
    if not np.allclose(d.T @ d, np.eye(3), atol=1e-4):
        raise ValueError("Неортогональная сетка не поддерживается")
    if np.prod(image.GetSize()) > 512 * 512 * 2500:
        raise ValueError("Слишком большой объём для этой версии")
    if not np.isfinite(sitk.GetArrayViewFromImage(image)).all():
        raise ValueError("В КТ есть NaN/Inf")


def load_source(path, dest):
    meta = {}
    if path.name.endswith(".zip"):
        extracted = dest / "dicom"
        extracted.mkdir()
        with zipfile.ZipFile(path) as archive:
            if sum(i.file_size for i in archive.infolist()) > MAX_BYTES:
                raise ValueError("Распакованный архив слишком большой")
            for i, item in enumerate(archive.infolist()):
                if not item.is_dir():
                    with archive.open(item) as src, open(
                        extracted / f"{i:06d}.dcm", "wb"
                    ) as out:
                        shutil.copyfileobj(src, out)
        ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(extracted)) or []
        if len(ids) != 1:
            raise ValueError(
                f"В архиве должно быть ровно 1 DICOM-серия; найдено {len(ids)}"
            )
        names = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(extracted), ids[0])
        ds = [pydicom.dcmread(n, stop_before_pixels=True) for n in names]
        if len(ds) < 2:
            raise ValueError("Нужна серия из двух и более срезов")
        ori = np.asarray(ds[0].ImageOrientationPatient, float)
        normal = np.cross(ori[:3], ori[3:])
        pos = []
        for d in ds:
            if int(getattr(d, "NumberOfFrames", 1)) != 1:
                raise ValueError("Enhanced/multiframe DICOM пока не поддерживается")
            if not np.allclose(
                np.asarray(d.ImageOrientationPatient, float), ori, atol=1e-4
            ):
                raise ValueError("Ориентация срезов неодинакова")
            if not np.allclose(
                np.asarray(d.PixelSpacing, float), np.asarray(ds[0].PixelSpacing, float)
            ):
                raise ValueError("Неодинаковый PixelSpacing")
            pos.append(np.asarray(d.ImagePositionPatient, float))
        delta = np.diff(pos, axis=0)
        dz = delta @ normal
        if np.any(np.abs(dz) < 1e-4) or not np.allclose(
            dz, dz[0], rtol=0.01, atol=0.01
        ):
            raise ValueError("Неравномерная сетка или дубли срезов")
        if np.max(np.linalg.norm(delta - dz[:, None] * normal, axis=1)) > 0.05:
            raise ValueError("Наклон gantry/shear пока не поддерживается")
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(names)
        image = reader.Execute()
        for key in [
            "PatientID",
            "StudyDate",
            "Modality",
            "Manufacturer",
            "SeriesInstanceUID",
        ]:
            meta[key] = str(getattr(ds[0], key, ""))
        meta["format"] = "DICOM"
    else:
        image = sitk.ReadImage(str(path))
        meta["format"] = "NIfTI"
    validate_image(image)
    return image, meta


@asynccontextmanager
async def lifespan(app):
    global ENGINE, MODEL_ERROR
    recover_interrupted_first_saves()
    cleanup_expired()
    engines, errors = load_ensembles(WEIGHTS, DEVICE, BATCH)
    ENGINES.update(engines)
    ENGINE = next(iter(ENGINES.values()), None)
    MODEL_ERROR = "; ".join(f"{k}: {v}" for k, v in errors.items()) or None
    if torch.cuda.is_available():
        LOG.warning(
            "GPU доступен: %s, память %.1f ГБ, CUDA %s",
            torch.cuda.get_device_name(0),
            torch.cuda.get_device_properties(0).total_memory / 1024**3,
            torch.version.cuda,
        )
    else:
        LOG.warning("GPU недоступен, расчёты пойдут на CPU (torch %s)", torch.__version__)
    for k, v in errors.items():
        LOG.error("Модель %s не загружена: %s", k, v)
    for k, e in ENGINES.items():
        LOG.warning("Модель %s готова: %s", k, e.version)
    STOP.clear()
    cleaner = threading.Thread(target=cleanup_loop, daemon=True)
    cleaner.start()
    LOG.warning(
        "Постоянные данные: %s; временные данные: %s; TTL: %.1f часов",
        DATA,
        TEMP,
        TTL / 3600,
    )
    yield
    STOP.set()
    cleaner.join(timeout=5)
    POOL.shutdown(wait=True)
    MESH_POOL.shutdown(wait=False)


app = FastAPI(title="Liver segmentation — temporary drafts", lifespan=lifespan)


@app.get("/health")
def health(x_client_session: str = Header("")):
    if re.fullmatch(r"[a-f0-9]{32}", x_client_session):
        touch_session(x_client_session)
    return dict(
        ok=True,
        model_ready=bool(ENGINES),
        models=[dict(id=k, name=MODEL_NAMES.get(k, k)) for k in ENGINES],
        device=str(DEVICE),
        model_error=MODEL_ERROR,
        storage_api=2,
        draft_ttl_hours=TTL / 3600,
    )


@app.get("/studies")
def studies(q: str = ""):
    with db() as connection:
        rows = connection.execute(
            "SELECT id,name,revision,updated FROM studies WHERE saved=1 AND name LIKE ? ORDER BY updated DESC",
            ("%" + q + "%",),
        ).fetchall()
    return [dict(r) for r in rows]


@app.post("/studies")
def upload(
    file: UploadFile = File(...),
    mask: UploadFile = File(None),
    series: str = Form(""),
    x_client_session: str = Header(""),
):
    owner = session_id(x_client_session)
    name = Path(file.filename or "scan.nii.gz").name
    ext = ".nii.gz" if name.lower().endswith(".nii.gz") else Path(name).suffix.lower()
    if ext not in (".nii", ".nii.gz", ".zip"):
        raise HTTPException(400, "Нужен NIfTI или ZIP одной DICOM-серии")
    sname = series_name(series, name)
    sid = uuid.uuid4().hex
    dest = DRAFTS / sid
    dest.mkdir()
    try:
        source = dest / ("upload_tmp" + ext)
        count = 0
        with source.open("wb") as out:
            while chunk := file.file.read(1024 * 1024):
                count += len(chunk)
                if count > MAX_BYTES:
                    raise ValueError("Превышен лимит загрузки")
                out.write(chunk)
        try:
            image, meta = load_source(source, dest)
        finally:
            source.unlink(missing_ok=True)
            shutil.rmtree(dest / "dicom", ignore_errors=True)
        sitk.WriteImage(image, str(dest / f"{sname}.nii.gz"))
        if mask is not None and mask.filename:
            read_upload_mask(mask, image, dest, sname)
        meta.update(
            spacing=list(image.GetSpacing()),
            origin=list(image.GetOrigin()),
            direction=list(image.GetDirection()),
            size=list(image.GetSize()),
        )
        r = dict(
            id=sid,
            name=name,
            original_name=name,
            series=sname,
            metadata=json.dumps(meta),
            saved=0,
            revision=0,
            report="",
            metrics=None,
            model=None,
            owner=owner,
            created=now_iso(),
            last_seen=time.time(),
        )
        with LOCK:
            atomic_json(dest / "draft.json", r)
        if (dest / f"mask_{sname}_0.nii.gz").exists():
            MESH_POOL.submit(mesh_job, sid, 0)  # 3D для эталонной маски – в фоне
        return dict(id=sid, saved=False)
    except Exception as e:
        shutil.rmtree(dest, ignore_errors=True)
        if isinstance(e, HTTPException):
            raise
        raise HTTPException(400, str(e))


def run_job(jid, sid, owner):
    try:
        with LOCK:
            JOBS[jid]["status"] = "running"
            r, path, is_draft = lookup(sid, owner)
            outpath = path if is_draft else result_path(owner, sid)
            outpath.mkdir(parents=True, exist_ok=True)
            if not is_draft:
                atomic_json(
                    outpath / "result.json",
                    dict(id=sid, owner=owner, last_seen=time.time()),
                )
        image = sitk.ReadImage(str(image_file(path, r)))

        def update(value):
            with LOCK:
                JOBS[jid]["progress"] = value

        engine = ENGINES[JOBS[jid]["model_id"]]
        only = JOBS[jid].get("slice_index")
        mask = engine.predict(image, update, only)
        image_mask = sitk.GetImageFromArray(mask)
        image_mask.CopyInformation(image)
        sitk.WriteImage(image_mask, str(outpath / "automatic_new.nii.gz"))
        with LOCK:
            os.replace(outpath / "automatic_new.nii.gz", outpath / "automatic.nii.gz")
            atomic_json(outpath / "automatic.json", dict(model=engine.version))
            if is_draft:
                touch_draft(path, r, True)
            else:
                atomic_json(
                    outpath / "result.json",
                    dict(id=sid, owner=owner, last_seen=time.time()),
                )
            JOBS[jid].update(status="done", model=engine.version, finished=time.time())
    except Exception as e:
        LOG.exception("Ошибка обработки исследования %s (задача %s)", sid, jid)
        with LOCK:
            JOBS[jid].update(status="error", error=str(e), finished=time.time())


@app.post("/studies/{sid}/predict")
def predict(
    sid: str, model: str = "", slice_index: int = -1, x_client_session: str = Header("")
):
    owner = session_id(x_client_session)
    with LOCK:
        r, path, draft = lookup(sid, owner)
        if not ENGINES:
            raise HTTPException(503, MODEL_ERROR or "Модель недоступна")
        model = model or next(iter(ENGINES))
        if model not in ENGINES:
            raise HTTPException(400, "Неизвестная модель")
        depth = int(json.loads(r["metadata"])["size"][2])
        if slice_index >= depth or slice_index < -1:
            raise HTTPException(400, "Некорректный номер среза")
        if active(sid):
            raise HTTPException(409, "Это исследование уже обрабатывается")
        jid = uuid.uuid4().hex
        JOBS[jid] = dict(
            study_id=sid,
            owner=owner,
            status="queued",
            progress=0,
            model_id=model,
            slice_index=None if slice_index < 0 else slice_index,
        )
        POOL.submit(run_job, jid, sid, owner)
    return dict(job_id=jid)


@app.get("/jobs/{jid}")
def job(jid: str, x_client_session: str = Header("")):
    owner = session_id(x_client_session)
    with LOCK:
        if jid not in JOBS:
            raise HTTPException(404, "Задача не найдена; сервер мог перезапуститься")
        if JOBS[jid]["owner"] != owner:
            raise HTTPException(403, "Задача другого сеанса")
        return dict(JOBS[jid])


@app.get("/studies/{sid}/bundle")
def bundle(sid: str, automatic: bool = False, x_client_session: str = Header("")):
    owner = session_id(x_client_session)
    with LOCK:
        r, path, draft = lookup(sid, owner)
        if draft:
            touch_draft(path, r)
        meta = json.loads(r["metadata"])
        image = sitk.ReadImage(str(image_file(path, r)))
        volume = sitk.GetArrayFromImage(image).astype(np.float32)
        working = path if draft else result_path(owner, sid)
        maskfile = working / "automatic.nii.gz" if automatic else mask_file(path, r)
        present = maskfile.exists()
        mask = (
            sitk.GetArrayFromImage(sitk.ReadImage(str(maskfile))).astype(np.uint8)
            if present
            else np.zeros(volume.shape, np.uint8)
        )
        model = r.get("model")
        if automatic and (working / "automatic.json").exists():
            model = json.loads(
                (working / "automatic.json").read_text(encoding="utf-8")
            ).get("model")
        info = dict(
            id=sid,
            name=r["name"],
            original_name=r.get("original_name") or r["name"],
            metadata=meta,
            saved=bool(r["saved"]),
            storage_name=r.get("storage_name"),
            revision=r["revision"],
            report=r.get("report") or "",
            has_mask=present,
            model=model,
            metrics=metrics(mask, image.GetSpacing()) if present else None,
            mesh_ready=bool(not automatic and present and mesh_file(path, r).exists()),
        )
        b = io.BytesIO()
        np.savez_compressed(
            b, volume=volume, mask=mask, info=np.array(json.dumps(info))
        )
        return Response(b.getvalue(), media_type="application/octet-stream")


@app.get("/studies/{sid}/mesh")
def get_mesh(sid: str, x_client_session: str = Header("")):
    owner = session_id(x_client_session)
    with LOCK:
        r, path, draft = lookup(sid, owner)
        if draft:
            touch_draft(path, r)
        cached = mesh_file(path, r)
        if cached.exists():
            return Response(cached.read_bytes(), media_type="application/octet-stream")
    out = build_mesh_cached(sid)  # ещё не готово: достраиваем (или ждём фоновую сборку)
    if out is None:
        raise HTTPException(404, "Нет маски для построения 3D")
    with LOCK:
        return Response(out.read_bytes(), media_type="application/octet-stream")


@app.post("/studies/{sid}/mesh")
def temporary_mesh(
    sid: str, mask: UploadFile = File(...), x_client_session: str = Header("")
):
    """3D для несохранённой маски: считается и сразу отдаётся, на диск не пишется."""
    owner = session_id(x_client_session)
    with LOCK:
        r, path, draft = lookup(sid, owner)
        meta = json.loads(r["metadata"])
    raw = mask.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(400, "Слишком большой файл маски")
    try:
        a = np.load(io.BytesIO(raw), allow_pickle=False)
        if (
            not isinstance(a, np.ndarray)
            or a.shape != tuple(reversed(meta["size"]))
            or not np.isin(a, [0, 1, 2]).all()
        ):
            raise ValueError("Неверная форма или классы маски")
        with MESH_LOCK:
            data = mesh_bytes(a.astype(np.uint8), meta["spacing"])
    except Exception as e:
        raise HTTPException(400, str(e))
    if data is None:
        raise HTTPException(400, "Маска пуста")
    return Response(data, media_type="application/octet-stream")


@app.post("/studies/{sid}/save")
def save(
    sid: str,
    mask: UploadFile = File(...),
    report: str = Form(""),
    model: str = Form(""),
    has_mask: bool = Form(True),
    base_revision: int = Form(...),
    folder_name: str = Form(""),
    x_client_session: str = Header(""),
):
    owner = session_id(x_client_session)
    with LOCK:
        r, path, draft = lookup(sid, owner)
        if active(sid):
            raise HTTPException(409, "Дождитесь завершения обработки")
        if base_revision != r["revision"]:
            raise HTTPException(
                409, "Версия на сервере изменилась. Откройте исследование заново."
            )
        first = not bool(r["saved"])
        if first:
            if not draft:
                raise HTTPException(
                    409,
                    "Это черновик старой версии. Загрузите исходное КТ заново; старые файлы оставлены без изменений.",
                )
            storage = check_name_available(folder_name)
        else:
            storage = r.get("storage_name") or sid
        moved = False
        written = None
        oldpath = path
        rev = int(r["revision"])
        try:
            raw = mask.file.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES:
                raise ValueError("Слишком большой файл маски")
            a = np.load(io.BytesIO(raw), allow_pickle=False)
            if not isinstance(a, np.ndarray):
                raise ValueError("Нужен массив NPY")
            image = sitk.ReadImage(str(image_file(path, r)))
            if (
                a.shape != tuple(reversed(image.GetSize()))
                or not np.isin(a, [0, 1, 2]).all()
            ):
                raise ValueError("Неверная форма или классы маски")
            m = metrics(a, image.GetSpacing()) if has_mask else None
            # Новая версия маски – только если она отличается от последней сохранённой.
            latest = mask_file(path, r)
            previous = (
                sitk.GetArrayFromImage(sitk.ReadImage(str(latest)))
                if latest.exists()
                else None
            )
            changed = bool(has_mask) and (
                previous is None or not np.array_equal(previous, a)
            )
            new_rev = rev + 1 if changed else rev
            if first:
                target = child_path(DATA, storage)
                os.replace(path, target)
                path = target
                moved = True
            if changed:
                image_mask = sitk.GetImageFromArray(a.astype(np.uint8))
                image_mask.CopyInformation(image)
                written = mask_file(path, r, new_rev)
                tmp = path / "pending_mask.nii.gz"
                sitk.WriteImage(image_mask, str(tmp))
                os.replace(tmp, written)
            stamp = now_iso()
            with db() as connection:
                if first:
                    connection.execute(
                        "INSERT INTO studies (id,name,metadata,saved,revision,report,metrics,model,updated,storage_name,original_name,series) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            sid,
                            storage,
                            r["metadata"],
                            1,
                            new_rev,
                            report,
                            None,
                            model,
                            stamp,
                            storage,
                            r.get("original_name") or r["name"],
                            r["series"],
                        ),
                    )
                else:
                    connection.execute(
                        "UPDATE studies SET revision=?,report=?,model=?,updated=? WHERE id=?",
                        (new_rev, report, model, stamp, sid),
                    )
        except Exception as e:
            try:
                if written is not None:
                    written.unlink(missing_ok=True)
                (path / "pending_mask.nii.gz").unlink(missing_ok=True)
            except OSError:
                LOG.exception("Не удалось убрать незавершённый файл")
            if moved:
                try:
                    os.replace(path, oldpath)
                except OSError:
                    LOG.exception(
                        "Перенос не откатан: будет попытка восстановления при запуске"
                    )
            if isinstance(e, HTTPException):
                raise
            raise HTTPException(400, str(e))
        try:
            if first:
                for junk in (
                    "draft.json",
                    "automatic.nii.gz",
                    "automatic.json",
                    "automatic_new.nii.gz",
                ):
                    (path / junk).unlink(missing_ok=True)
            shutil.rmtree(result_path(owner, sid), ignore_errors=True)
        except OSError:
            LOG.exception("Сохранено, но не удалось убрать временные файлы %s", sid)
        if changed:
            MESH_POOL.submit(mesh_job, sid, new_rev)  # 3D новой версии – в фоне, после ответа
        return dict(
            id=sid,
            saved=True,
            name=storage if first else r["name"],
            storage_name=storage,
            revision=new_rev,
            metrics=m,
            new_mask=changed,
        )


def delete_draft(sid, owner):
    validate_id(sid)
    if saved_row(sid) is not None:
        raise HTTPException(
            409, "Сохранённые и старые записи этим методом не удаляются"
        )
    path = DRAFTS / sid
    if not (path / "draft.json").exists():
        return
    r = json.loads((path / "draft.json").read_text(encoding="utf-8"))
    if r["owner"] != owner:
        raise HTTPException(403, "Черновик другого сеанса")
    if active(sid):
        raise HTTPException(409, "Исследование ещё обрабатывается")
    shutil.rmtree(path)
    for jid in list(JOBS):
        if JOBS[jid]["study_id"] == sid and JOBS[jid]["owner"] == owner:
            JOBS.pop(jid)


@app.delete("/studies/{sid}/draft")
def discard_draft(sid: str, x_client_session: str = Header("")):
    owner = session_id(x_client_session)
    with LOCK:
        delete_draft(sid, owner)
    return dict(deleted=True)


@app.delete("/studies/{sid}/working")
def discard_working(sid: str, x_client_session: str = Header("")):
    owner = session_id(x_client_session)
    validate_id(sid)
    with LOCK:
        if active(sid, owner):
            raise HTTPException(409, "Обработка ещё выполняется")
        shutil.rmtree(result_path(owner, sid), ignore_errors=True)
    return dict(deleted=True)


@app.delete("/session/temporary")
def discard_session(x_client_session: str = Header("")):
    owner = session_id(x_client_session)
    with LOCK:
        if any(
            j["owner"] == owner and j["status"] in ("queued", "running")
            for j in JOBS.values()
        ):
            raise HTTPException(409, "Дождитесь завершения задач сеанса")
        for manifest in list(DRAFTS.glob("*/draft.json")):
            r = json.loads(manifest.read_text(encoding="utf-8"))
            if r["owner"] == owner:
                delete_draft(r["id"], owner)
        shutil.rmtree(RESULTS / owner, ignore_errors=True)
    return dict(deleted=True)