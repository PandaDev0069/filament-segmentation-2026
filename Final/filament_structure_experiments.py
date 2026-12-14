"""Runtime embedded in the standalone filament structure ablation notebook.

The preceding notebook cells supply the frozen baseline implementation/helpers.
Nothing in this module executes on import. Original notebooks and caches are read-only.
"""
import gc
import pickle
from dataclasses import dataclass
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components as graph_components
from skimage.morphology import skeletonize
from skimage.graph import route_through_array
from sklearn.ensemble import HistGradientBoostingRegressor

STUDY_VERSION = "filament-structure-ablation-v1"
AFFINITY_OFFSETS = ((0, 1), (1, -1), (1, 0), (1, 1))
ARMS = {
    "E1_mask": {"spine": 0., "topology": 0., "affinity": 0.},
    "E2_spine": {"spine": .3, "topology": 0., "affinity": 0.},
    "E3_connectivity": {"spine": .3, "topology": .2, "affinity": 0.},
    "E4_affinity": {"spine": .3, "topology": .2, "affinity": .2},
}
STUDY_METRICS = ["pq", "sq", "rq", "pixel_dice", "pixel_iou",
                 "instance_precision", "instance_recall", "small_recall",
                 "fragmented_gt", "merged_predictions", "spine_coverage"]


def structure_log(message):
    line = time.strftime("%Y-%m-%d %H:%M:%S")+" "+message
    print(line, flush=True)
    if globals().get("STRUCTURE_ACTIVE_LOG"):
        with Path(STRUCTURE_ACTIVE_LOG).open("a", encoding="utf-8") as stream:
            stream.write(line+"\n")


def pair_slices(shape, dy, dx):
    h, w = shape
    a = (slice(max(0, -dy), min(h, h-dy)), slice(max(0, -dx), min(w, w-dx)))
    b = (slice(max(0, dy), min(h, h+dy)), slice(max(0, dx), min(w, w+dx)))
    return a, b


def compact_labels(labels, min_area=1):
    areas = np.bincount(np.asarray(labels, np.int32).ravel())
    ids = np.flatnonzero(areas >= min_area)
    ids = ids[ids != 0]
    lut = np.zeros(len(areas), np.int32)
    lut[ids] = np.arange(1, len(ids)+1)
    return lut[labels]


def annotation_crop(annotation, shape=(2048, 2048)):
    """Integer translation preserves COCO rasterization without decoding a full disk."""
    seg = annotation["segmentation"]
    if not isinstance(seg, list):
        full = seg_decode_gt(annotation, shape)
        yy, xx = np.nonzero(full)
        if not len(xx):
            raise ValueError("Empty annotation")
        x0, y0, x1, y1 = int(xx.min()), int(yy.min()), int(xx.max())+1, int(yy.max())+1
        return (slice(y0, y1), slice(x0, x1)), full[y0:y1, x0:x1]
    points = np.concatenate([np.asarray(p, float).reshape(-1, 2) for p in seg])
    x0, y0 = np.maximum(0, np.floor(points.min(0)).astype(int)-2)
    x1, y1 = np.minimum([shape[1], shape[0]], np.ceil(points.max(0)).astype(int)+3)
    shifted = [(np.asarray(p).reshape(-1, 2)-[x0, y0]).ravel().tolist() for p in seg]
    rle = seg_coco_mask.merge(seg_coco_mask.frPyObjects(shifted, int(y1-y0), int(x1-x0)))
    return (slice(int(y0), int(y1)), slice(int(x0), int(x1))), seg_coco_mask.decode(rle).astype(bool)


def raster_spine(annotation, shape):
    points = np.asarray(annotation["spine"], float).reshape(-1, 2)
    if len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("Invalid spine annotation")
    out = np.zeros(shape, np.uint8)
    cv2.polylines(out, [np.rint(points*16).astype(np.int32)], False, 1, 1,
                  lineType=cv2.LINE_8, shift=4)
    return out


class StructureStudy:
    def __init__(self, data_root, out, settings, baseline_cache=None, reference_cache=None):
        self.out, self.settings = Path(out).resolve(), dict(settings)
        self.out.mkdir(parents=True, exist_ok=True)
        globals()["STRUCTURE_ACTIVE_LOG"] = self.out / "progress.log"
        self.base = AnnotatedTrainExperiment(data_root, self.out / "data", reference_cache,
                    smoke=settings["mode"] == "smoke", multiview=True)
        self.cache = Path(baseline_cache).resolve() if baseline_cache else None
        if self.cache:
            old = json.loads((self.cache / "experiment.json").read_text())
            if old["annotation_sha256"] != self.base.annotation_hash or not old.get("multiview"):
                raise ValueError("Baseline cache annotation/input provenance mismatch")
            if old["filter_config"] != self.base.cfg:
                raise ValueError("Baseline cache preprocessing settings mismatch")
            old_records = {r["name"]: r for r in old["records"]}
            for r in self.base.records:
                prior = old_records[r["name"]]
                if prior["split"] != r["split"] or prior["image_ids"] != r["image_ids"]:
                    raise ValueError("Baseline cache split mismatch")
        groups = sorted({r["group"] for r in self.base.train_records})
        shuffled = np.random.default_rng(settings["seed"]+101).permutation(groups)
        n = max(1, min(len(groups)-1, round(len(groups)*.2)))
        tune_groups = set(shuffled[:n])
        self.fit = [r for r in self.base.train_records if r["group"] not in tune_groups]
        self.calibration = [r for r in self.base.train_records if r["group"] in tune_groups]
        self.evaluation = self.base.val_records
        if not self.fit or not self.calibration:
            raise ValueError("Need at least two training dates for calibration")
        self.partition = {r["name"]: split for split, rows in
                          (("fit", self.fit), ("calibration", self.calibration), ("evaluation", self.evaluation))
                          for r in rows}
        self.signature = payload_hash({"version": STUDY_VERSION, "source": STRUCTURE_SOURCE_SHA256,
                    "annotation": self.base.annotation_hash, "partition": self.partition,
                    "settings": {k: v for k, v in settings.items() if k != "workers"}})
        journal = self.out / "study.json"
        if journal.exists() and json.loads(journal.read_text())["signature"] != self.signature:
            raise ValueError("Study settings changed: choose a new output directory")
        atomic_json(journal, {"signature": self.signature, "settings": settings,
                    "annotation_sha256": self.base.annotation_hash, "partition": self.partition,
                    "arms": ARMS, "initialization": "same seeded random weights; no historical checkpoint",
                    "evaluation_caveat": "Historical validation previously used for model selection; not a new untouched holdout."})
        for folder in ("targets", "tables", "figures", "models", "predictions", "postprocessing"):
            (self.out / folder).mkdir(exist_ok=True)
        pd.DataFrame([{"image": r["name"], "date": r["group"], "partition": self.partition[r["name"]],
                    "annotators": len(r["image_ids"])} for r in self.base.records]).to_csv(
                        self.out / "tables/partition.csv", index=False)

    def input_path(self, record):
        return ((self.cache / "prepared/images" / record["output_name"]) if self.cache
                else self.base.paths(record)["image"])

    def target_path(self, view):
        return self.out / "targets" / f"{view}.npz"

    def prepare_one(self, record):
        if self.cache:
            meta = json.loads((self.cache / "prepared/metadata" / (Path(record["name"]).stem+".json")).read_text())
            if meta["source_sha256"] != seg_sha256(self.base.data / record["source"]):
                raise ValueError("Raw source changed")
            if seg_sha256(self.input_path(record)) != meta["output_sha256"][record["output_name"]+":images"]:
                raise ValueError("Cached normalized pixels changed")
        else:
            self.base.prepare_one(record)
        for view in record["image_ids"]:
            path = self.target_path(view)
            if path.exists():
                continue
            ids = np.zeros((2048, 2048), np.uint16)
            line = np.zeros(ids.shape, np.uint8)
            for i, ann in enumerate(sorted(self.base.annotations[view], key=lambda a: str(a["id"])), 1):
                box, mask = annotation_crop(ann)
                region = ids[box]
                overlap = mask & (region > 0)
                region[mask & ~overlap] = i
                region[overlap] = 65535
                line |= raster_spine(ann, ids.shape)
            distance = cv2.distanceTransform(1-line, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            heat = np.rint(255*np.exp(-.5*(distance/1.5)**2)).astype(np.uint8)
            temporary = path.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, ids=ids, spine=heat)
            temporary.replace(path)
        return record["name"]

    def prepare(self):
        with ThreadPoolExecutor(max_workers=self.settings["workers"]) as pool:
            futures = [pool.submit(self.prepare_one, r) for r in self.base.records]
            for i, future in enumerate(as_completed(futures), 1):
                future.result()
                if i % 50 == 0 or i == len(futures):
                    structure_log(f"Verified normalized pixels and prepared structural targets {i}/{len(futures)}")
        rows = []
        for r in self.fit:
            for view in r["image_ids"]:
                for a in self.base.annotations[view]:
                    p = np.asarray(a["spine"]).reshape(-1, 2)
                    length = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
                    rows.append({"image": r["name"], "view": view, "area": a["area"],
                                 "spine_length": length, "effective_width": a["area"]/max(length, 1)})
        audit = pd.DataFrame(rows)
        audit.to_csv(self.out / "tables/fit_morphology.csv", index=False)
        return audit


class StructureDataset(Dataset):
    def __init__(self, study):
        self.study, self.records, self.epoch = study, study.fit, 0

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        seed = self.study.settings["seed"]
        rng = np.random.default_rng(seed+self.epoch*100003+index)
        offset = int(hashlib.sha256((str(seed)+r["name"]).encode()).hexdigest()[:8], 16)
        view = r["image_ids"][(offset+self.epoch) % len(r["image_ids"])]
        image = cv2.imread(str(self.study.input_path(r)), cv2.IMREAD_GRAYSCALE)
        with np.load(self.study.target_path(view)) as a:
            ids, spine = a["ids"], a["spine"]
        k, flip = int(rng.integers(4)), rng.random() < .5
        arrays = [np.rot90(v, k) for v in (image, ids, spine)]
        if flip:
            arrays = [np.fliplr(v) for v in arrays]
        image, ids, spine = [np.ascontiguousarray(v) for v in arrays]
        gamma, gain = rng.uniform(.9, 1.1), rng.uniform(.95, 1.05)
        lut = np.rint(255*np.clip(gain*(np.arange(256)/255.)**gamma, 0, 1)).astype(np.uint8)
        return (torch.from_numpy(lut[image][None]).float()/255,
                torch.from_numpy(ids.astype(np.int32)), torch.from_numpy(spine[None]).float()/255)


class StructureUNet(ThreeLevelUNet):
    """All arms contain identically initialized heads; only loss weights change."""
    def __init__(self, channels=8):
        super().__init__(channels)
        self.spine_head = nn.Conv2d(channels, 1, 1)
        self.affinity_head = nn.Conv2d(channels, 4, 1)

    def forward(self, x):
        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool(e1))
        e3 = self.encoder3(self.pool(e2))
        z = self.bottleneck(self.pool(e3))
        z = self.decoder3(torch.cat([F.interpolate(z, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], 1))
        z = self.decoder2(torch.cat([F.interpolate(z, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], 1))
        z = self.decoder1(torch.cat([F.interpolate(z, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], 1))
        return {"mask": self.head(z), "spine": self.spine_head(z),
                "affinity": self.affinity_head(z[..., ::2, ::2])}


def threaded_structure_batches(dataset, seed, workers):
    """Bounded ordered prefetch; independent per-item RNG keeps all arms identical."""
    order = iter(np.random.default_rng(seed).permutation(len(dataset)).tolist())
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in range(min(workers, len(dataset))):
            pending.append(pool.submit(dataset.__getitem__, next(order)))
        while pending:
            arrays = pending.popleft().result()
            index = next(order, None)
            if index is not None:
                pending.append(pool.submit(dataset.__getitem__, index))
            yield tuple(array.unsqueeze(0) for array in arrays)


def soft_erode(x):
    return torch.minimum(-F.max_pool2d(-x, (3, 1), 1, (1, 0)),
                         -F.max_pool2d(-x, (1, 3), 1, (0, 1)))


def soft_skeleton(x, iterations=16):
    opened = F.max_pool2d(soft_erode(x), 3, 1, 1)
    result = F.relu(x-opened)
    for _ in range(iterations):
        x = soft_erode(x)
        delta = F.relu(x-F.max_pool2d(soft_erode(x), 3, 1, 1))
        result = result+F.relu(delta-result*delta)
    return result


def cldice_loss(probability, truth):
    pred_s, true_s = soft_skeleton(probability), soft_skeleton(truth)
    precision = ((pred_s*truth).sum()+1e-5)/(pred_s.sum()+1e-5)
    recall = ((true_s*probability).sum()+1e-5)/(true_s.sum()+1e-5)
    return 1-2*precision*recall/(precision+recall+1e-5)


def instance_topology_loss(probability, ids, step=0):
    """Native-grid, instance-balanced crops; other instances are ignored."""
    losses = []
    unique = torch.unique(ids)
    unique = unique[(unique > 0) & (unique != 65535)]
    if len(unique):
        chosen = torch.roll(unique, shifts=-(step % len(unique)))[:4]
        for instance in chosen:
            yy, xx = torch.where(ids[0] == instance)
            y0, y1 = max(0, int(yy.min())-12), min(ids.shape[-2], int(yy.max())+13)
            x0, x1 = max(0, int(xx.min())-12), min(ids.shape[-1], int(xx.max())+13)
            region = ids[:, None, y0:y1, x0:x1]
            valid = (region == 0) | (region == instance)
            losses.append(cldice_loss(probability[..., y0:y1, x0:x1]*valid, (region == instance).float()))
    return torch.stack(losses).mean() if losses else probability.sum()*0


def affinity_loss(logits, ids):
    sampled = ids[..., ::2, ::2]
    losses = []
    for channel, (dy, dx) in enumerate(AFFINITY_OFFSETS):
        a, b = pair_slices(sampled.shape[-2:], dy, dx)
        u, v = sampled[(..., *a)], sampled[(..., *b)]
        valid = ((u > 0) | (v > 0)) & (u != 65535) & (v != 65535)
        same = (u == v) & (u > 0)
        raw = F.binary_cross_entropy_with_logits(logits[:, channel][(..., *a)].float(), same.float(), reduction="none")
        parts = [raw[valid & selection].mean() for selection in (same, ~same) if (valid & selection).any()]
        if parts:
            losses.append(torch.stack(parts).mean())
    return torch.stack(losses).mean() if losses else logits.sum()*0


def structure_loss(outputs, ids, spine, weights, step):
    mask = (ids[:, None] > 0).float()
    components = {"mask": segmentation_loss(outputs["mask"], mask, 5., .7)}
    if weights["spine"]:
        bce = F.binary_cross_entropy_with_logits(outputs["spine"].float(), spine,
                            pos_weight=torch.tensor(20., device=spine.device))
        p = outputs["spine"].float().sigmoid()
        dice = 1-(2*(p*spine).sum()+1)/(p.sum()+spine.sum()+1)
        components["spine"] = .5*(bce+dice)
    if weights["topology"]:
        components["topology"] = instance_topology_loss(outputs["mask"].float().sigmoid(), ids, step)
    if weights["affinity"]:
        components["affinity"] = affinity_loss(outputs["affinity"], ids)
    total = components["mask"]+sum(weights[k]*v for k, v in components.items() if k != "mask")
    return total, {k: float(v.detach()) for k, v in components.items()}


def train_structure_arm(study, arm):
    settings, weights = study.settings, ARMS[arm]
    folder = study.out / "models" / arm
    folder.mkdir(exist_ok=True)
    seed_everything(settings["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and settings["mode"] == "full":
        raise RuntimeError("Full native training requires CUDA")
    # Eight outer loader threads each perform vectorized CPU work. One inner Torch
    # thread avoids oversubscribing the 20-logical-processor laptop.
    torch.set_num_threads(1)
    model = StructureUNet(settings["base_channels"]).to(device)
    initial_hash = hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=1e-4)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    last = folder / "last.pt"
    history, start = [], 0
    if last.exists():
        saved = torch.load(last, map_location=device, weights_only=False)
        if saved["signature"] != study.signature or saved["arm"] != arm or saved["initial_hash"] != initial_hash:
            raise ValueError("Checkpoint provenance mismatch")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        history, start = saved["history"], saved["epoch"]
    data = StructureDataset(study)
    structure_log(f"{arm}: {len(data)} native images/epoch, {settings['epochs']} fixed epochs, start={start}")
    for epoch in range(start, settings["epochs"]):
        seed_everything(settings["seed"]+epoch)
        data.epoch = epoch
        loader = threaded_structure_batches(data, settings["seed"]+epoch, settings["workers"])
        model.train()
        optimizer.zero_grad(set_to_none=True)
        totals, began = defaultdict(float), time.perf_counter()
        for step, (image, ids, spine) in enumerate(loader, 1):
            image, ids, spine = (v.pin_memory().to(device, non_blocking=True) if amp else v.to(device)
                                 for v in (image, ids, spine))
            group_start = ((step-1)//settings["accumulation"])*settings["accumulation"]
            group_size = min(settings["accumulation"], len(data)-group_start)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                outputs = model(image)
                loss, parts = structure_loss(outputs, ids, spine, weights, epoch*len(data)+step)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{arm} nonfinite loss at {epoch+1}/{step}")
            scaler.scale(loss/group_size).backward()
            if step % settings["accumulation"] == 0 or step == len(data):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            totals["total"] += float(loss.detach())
            for k, v in parts.items():
                totals[k] += v
            if step % 50 == 0 or step == len(data):
                structure_log(f"{arm} epoch {epoch+1}/{settings['epochs']} step {step}/{len(data)} loss={totals['total']/step:.4f}")
        row = {"arm": arm, "epoch": epoch+1, **{k: v/len(data) for k, v in totals.items()},
               "seconds": time.perf_counter()-began}
        history.append(row)
        atomic_checkpoint(last, {"signature": study.signature, "arm": arm, "epoch": epoch+1,
                    "initial_hash": initial_hash, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(), "history": history})
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        structure_log(f"{arm} epoch {epoch+1} complete ({row['seconds']:.1f}s)")
    model.eval()
    atomic_json(folder / "complete.json", {"signature": study.signature, "arm": arm,
                "initial_hash": initial_hash, "epochs": len(history), "checkpoint_sha256": seg_sha256(last),
                "checkpoint_policy": "fixed final epoch; evaluation labels never used for selection"})
    return model, device, pd.DataFrame(history)


def infer_structure_arm(study, arm, model, device):
    folder = study.out / "predictions" / arm
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint_hash = seg_sha256(study.out / "models" / arm / "last.pt")
    records = study.calibration+study.evaluation
    model.eval()
    def encode(target, probabilities):
        arrays = {k: np.rint(v*65535).astype(np.uint16) for k, v in probabilities.items()}
        temporary = target.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **arrays, checkpoint_hash=checkpoint_hash)
        temporary.replace(target)
    pending = deque()
    with ThreadPoolExecutor(max_workers=study.settings["workers"]) as pool:
        for i, r in enumerate(records, 1):
            target = folder / (Path(r["name"]).stem+".npz")
            if target.exists():
                with np.load(target) as z:
                    if str(z["checkpoint_hash"]) == checkpoint_hash:
                        continue
                raise ValueError("Prediction checkpoint mismatch")
            image = cv2.imread(str(study.input_path(r)), cv2.IMREAD_GRAYSCALE)
            x = torch.from_numpy(image[None, None]).float().div_(255).to(device)
            with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                outputs = model(x)
            probabilities = {k: v[0].float().sigmoid().cpu().numpy()
                             for k, v in outputs.items() if k != "affinity" or arm == "E4_affinity"}
            pending.append(pool.submit(encode, target, probabilities))
            if len(pending) >= study.settings["workers"]:
                pending.popleft().result()
            if i % 25 == 0 or i == len(records):
                structure_log(f"{arm} predictions dispatched {i}/{len(records)} (bounded CPU encoding queue)")
        for future in pending:
            future.result()


def load_structure_prediction(study, arm, record):
    path = study.out / "predictions" / arm / (Path(record["name"]).stem+".npz")
    with np.load(path) as z:
        result = {k: z[k].astype(np.float32)/65535 for k in ("mask", "spine")}
        if "affinity" in z:
            result["affinity"] = z["affinity"].astype(np.float32)/65535
    return result


def affinity_instances(mask, affinities, threshold=.5):
    """Native foreground graph; all four undirected 8-neighbor edge directions."""
    yy, xx = np.nonzero(mask)
    if not len(xx):
        return np.zeros(mask.shape, np.int32)
    nodes = np.full(mask.shape, -1, np.int32)
    nodes[yy, xx] = np.arange(len(xx))
    rows, cols = [], []
    for channel, (dy, dx) in enumerate(AFFINITY_OFFSETS):
        a, b = pair_slices(mask.shape, dy, dx)
        affinity = cv2.resize(affinities[channel], (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_LINEAR)
        valid = mask[a] & mask[b] & (affinity[a] >= threshold)
        rows.append(nodes[a][valid]); cols.append(nodes[b][valid])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(len(rows), np.uint8), (rows, cols)), shape=(len(xx), len(xx))).tocsr()
    _, labels = graph_components(graph, directed=False)
    out = np.zeros(mask.shape, np.int32)
    out[yy, xx] = labels+1
    return compact_labels(out)


def reconnect_instances(labels, probability, spine, affinities, maximum_gap=12):
    """Connect supported, facing endpoints; labels/GT are never consulted beyond predictions."""
    labels = compact_labels(labels, 8)
    endpoints, vectors, widths, owners = [], [], [], []
    boxes = ndi.find_objects(labels)
    for identity, box in enumerate(boxes, 1):
        if box is None:
            continue
        mask = labels[box] == identity
        skel = skeletonize(mask)
        degree = cv2.filter2D(skel.astype(np.uint8), cv2.CV_16U, np.ones((3, 3), np.uint8))-skel
        points = np.argwhere(skel)
        distance = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        for endpoint in np.argwhere(skel & (degree == 1)):
            local = points[np.linalg.norm(points-endpoint, axis=1) <= 9]
            if len(local) < 4:
                continue
            center = local.mean(0)
            _, axes = np.linalg.eigh(np.cov(local.T))
            direction = axes[:, -1]
            direction *= 1 if np.dot(direction, endpoint-center) >= 0 else -1
            endpoints.append(endpoint+np.array([box[0].start, box[1].start]))
            vectors.append(direction)
            widths.append(max(1., 2*float(np.median(distance[local[:, 0], local[:, 1]]))))
            owners.append(identity)
    if len(endpoints) < 2 or len(endpoints) > 600:
        return labels, {"proposed": 0, "accepted": 0, "endpoint_limit_skip": int(len(endpoints)>600)}
    endpoints, vectors, widths = np.array(endpoints), np.array(vectors), np.array(widths)
    pairs = sorted(cKDTree(endpoints).query_pairs(maximum_gap), key=lambda pair: np.linalg.norm(endpoints[pair[0]]-endpoints[pair[1]]))
    parents = np.arange(labels.max()+1)
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]; i = parents[i]
        return i
    used, accepted = set(), 0
    affinity_mean = cv2.resize(affinities.mean(0), (labels.shape[1], labels.shape[0]))
    for i, j in pairs:
        a, b = owners[i], owners[j]
        if a == b or root(a) == root(b) or i in used or j in used:
            continue
        delta = endpoints[j]-endpoints[i]
        length = np.linalg.norm(delta)
        if length < 2 or np.dot(vectors[i], delta/length) < .6 or np.dot(vectors[j], -delta/length) < .6:
            continue
        if max(widths[i], widths[j])/min(widths[i], widths[j]) > 2.5:
            continue
        lo = np.maximum(0, np.minimum(endpoints[i], endpoints[j])-5)
        hi = np.minimum(labels.shape, np.maximum(endpoints[i], endpoints[j])+6)
        box = (slice(lo[0], hi[0]), slice(lo[1], hi[1]))
        patch = labels[box]
        other = (patch > 0) & (patch != a) & (patch != b)
        support = .7*probability[box]+.3*spine[box]
        costs = -np.log(np.maximum(support, .01))+1
        costs[other] = 1e6
        route, _ = route_through_array(costs, tuple(endpoints[i]-lo), tuple(endpoints[j]-lo), fully_connected=True)
        path = np.asarray(route)+lo
        if len(route) > 1.8*length+2 or other[path[:, 0]-lo[0], path[:, 1]-lo[1]].any():
            continue
        gap = labels[path[:, 0], path[:, 1]] == 0
        if not gap.any():
            continue
        gy, gx = path[gap].T
        if probability[gy, gx].mean() < .15 or spine[gy, gx].mean() < .2 or affinity_mean[gy, gx].mean() < .35:
            continue
        bridge = np.zeros(patch.shape, np.uint8)
        thickness = max(1, min(6, round(min(widths[i], widths[j])*.6)))
        cv2.polylines(bridge, [(path-lo)[:, ::-1].astype(np.int32)], False, 1, thickness)
        if np.any(bridge & other):
            continue
        patch[bridge.astype(bool) & (patch == 0)] = a
        parents[root(b)] = root(a)
        accepted += 1; used.update([i, j])
    lut = np.array([root(i) for i in range(len(parents))], np.int32)
    return compact_labels(lut[labels]), {"proposed": len(pairs), "accepted": accepted, "endpoint_limit_skip": 0}


def predicted_instances(study, arm, record, reconnect=False, affinity_decode=True):
    p = load_structure_prediction(study, arm, record)
    binary = p["mask"][0] >= study.settings["threshold"]
    audit = {"proposed": 0, "accepted": 0, "endpoint_limit_skip": 0}
    if arm == "E4_affinity" and affinity_decode:
        labels = affinity_instances(binary, p["affinity"])
        if reconnect:
            labels, audit = reconnect_instances(labels, p["mask"][0], p["spine"][0], p["affinity"])
    else:
        labels = cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)[1]
    return compact_labels(labels, study.settings["min_area"]), p, audit


def score_structure_labels(study, record, labels, arm):
    rows = []
    for view in record["image_ids"]:
        truth = study.base.ground_truth(record, view)
        score, iou, matches, union = seg_evaluate(labels, truth)
        areas = np.array([m.sum() for m in truth])
        pred_areas = np.bincount(labels.ravel())[1:]
        intersections = iou*(areas[:, None]+pred_areas[None, :])/(1+iou)
        substantial = (intersections >= 8) & (intersections/areas[:, None] >= .1)
        small = areas < 350
        matched = np.zeros(len(truth), bool)
        for g, _, _ in matches:
            matched[g] = True
        line = np.zeros(labels.shape, np.uint8)
        for ann in study.base.annotations[view]:
            line |= raster_spine(ann, labels.shape)
        covered = cv2.dilate((labels > 0).astype(np.uint8), np.ones((5, 5), np.uint8))
        rows.append({"experiment": arm, "image": record["name"], "date": record["group"],
                    "partition": study.partition[record["name"]], "annotator": view, **score,
                    "small_gt": int(small.sum()), "small_tp": int(matched[small].sum()),
                    "small_recall": float(matched[small].mean()) if small.any() else np.nan,
                    "fragmented_gt": int((substantial.sum(1) >= 2).sum()),
                    "merged_predictions": int((substantial.sum(0) >= 2).sum()),
                    "spine_coverage": float(covered[line > 0].mean())})
    return rows


def evaluate_structure_arm(study, arm, reconnect=False, scorer=None, cutoff=0., affinity_decode=True):
    label = ("E4_connected_component_control" if not affinity_decode else
             ("E6_candidate_scoring" if scorer is not None else ("E5_reconnection" if reconnect else arm)))
    output = study.out / "postprocessing" / label
    output.mkdir(exist_ok=True)
    rows, audits = [], []
    records = study.calibration+study.evaluation
    def work(record):
        labels, prediction, audit = predicted_instances(study, arm, record, reconnect, affinity_decode)
        if scorer is not None:
            features = component_features(labels, prediction, cv2.imread(str(study.input_path(record)), 0))
            if len(features):
                confidence = np.clip(scorer.predict(features[FEATURE_NAMES]), 0, 1)
                keep = np.zeros(labels.max()+1, bool)
                keep[features.identity.to_numpy()] = confidence >= cutoff
                labels = compact_labels(np.where(keep[labels], labels, 0))
        temporary = output / (Path(record["name"]).stem+".tmp.npz")
        np.savez_compressed(temporary, labels=labels.astype(np.uint16))
        temporary.replace(output / (Path(record["name"]).stem+".npz"))
        return score_structure_labels(study, record, labels, label), {"image": record["name"], **audit}
    with ThreadPoolExecutor(max_workers=study.settings["workers"]) as pool:
        futures = [pool.submit(work, r) for r in records]
        for i, future in enumerate(as_completed(futures), 1):
            scores, audit = future.result(); rows.extend(scores); audits.append(audit)
            if i % 25 == 0 or i == len(futures):
                structure_log(f"{label} scored {i}/{len(futures)} images")
    per_view = pd.DataFrame(rows)
    per_image = per_view.groupby(["experiment", "partition", "image", "date"], as_index=False)[
                    STUDY_METRICS+["gt_instances", "pred_instances", "instance_tp", "instance_fp", "instance_fn", "small_gt", "small_tp"]].mean()
    per_view.to_csv(study.out / "tables" / (label+"_per_annotator.csv"), index=False)
    per_image.to_csv(study.out / "tables" / (label+"_per_image.csv"), index=False)
    pd.DataFrame(audits).to_csv(study.out / "tables" / (label+"_connections.csv"), index=False)
    return per_image


FEATURE_NAMES = ["log_area", "log_span", "elongation", "width", "compactness", "solidity",
                 "mask_mean", "mask_q10", "spine_mean", "spine_fraction", "skeleton_length", "branch_fraction",
                 "relative_darkness", "radial_position"]


def component_features(labels, prediction, image):
    rows = []
    for identity, box in enumerate(ndi.find_objects(labels), 1):
        if box is None:
            continue
        mask = labels[box] == identity
        yy, xx = np.nonzero(mask)
        area = len(xx)
        covariance = np.linalg.eigvalsh(np.cov(np.array([yy, xx]))) if area > 2 else [0, 0]
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perimeter = sum(cv2.arcLength(c, True) for c in contours)
        hull = cv2.convexHull(np.column_stack([xx, yy]).astype(np.int32))
        skel = skeletonize(mask)
        degree = cv2.filter2D(skel.astype(np.uint8), cv2.CV_16U, np.ones((3, 3), np.uint8))-skel
        prob, spine = prediction["mask"][0][box][mask], prediction["spine"][0][box][mask]
        expanded = (slice(max(0, box[0].start-8), min(labels.shape[0], box[0].stop+8)),
                    slice(max(0, box[1].start-8), min(labels.shape[1], box[1].stop+8)))
        background = image[expanded][labels[expanded] == 0].astype(float)/255
        intensity = image[box][mask].mean()/255
        darkness = (np.median(background)-intensity)/(np.std(background)+.02) if len(background) else 0.
        center = np.array(labels.shape)/2
        point = np.array([yy.mean()+box[0].start, xx.mean()+box[1].start])
        rows.append({"identity": identity, "log_area": np.log1p(area), "log_span": np.log1p(max(mask.shape)),
                    "elongation": np.sqrt((covariance[-1]+1)/(covariance[0]+1)),
                    "width": area/max(int(skel.sum()), 1), "compactness": 4*np.pi*area/max(perimeter**2, 1),
                    "solidity": area/max(cv2.contourArea(hull), 1), "mask_mean": prob.mean(), "mask_q10": np.quantile(prob, .1),
                    "spine_mean": spine.mean(), "spine_fraction": (spine >= .35).mean(),
                    "skeleton_length": int(skel.sum()), "branch_fraction": (degree[skel] > 2).mean() if skel.any() else 0,
                    "relative_darkness": darkness, "radial_position": np.linalg.norm(point-center)/(min(labels.shape)/2)})
    return pd.DataFrame(rows, columns=["identity"]+FEATURE_NAMES)


def fit_candidate_scorer(study):
    """Fit/calibrate only on dates withheld from ALL segmentation training."""
    groups = sorted({r["group"] for r in study.calibration})
    order = np.random.default_rng(study.settings["seed"]+202).permutation(groups)
    n = max(1, round(len(groups)/3))
    cutoff_dates = set(order[:n])
    rows, bundles = [], {}
    for i, record in enumerate(study.calibration, 1):
        labels, prediction, _ = predicted_instances(study, "E4_affinity", record, True)
        features = component_features(labels, prediction, cv2.imread(str(study.input_path(record)), 0))
        targets = np.zeros(labels.max())
        for view in record["image_ids"]:
            _, _, matches, _ = seg_evaluate(labels, study.base.ground_truth(record, view))
            for _, p, _ in matches:
                targets[p] += 1/len(record["image_ids"])
        features["target"] = targets
        features["image"], features["date"] = record["name"], record["group"]
        rows.append(features)
        if record["group"] in cutoff_dates:
            bundles[record["name"]] = (record, labels, features)
        if i % 25 == 0 or i == len(study.calibration):
            structure_log(f"Candidate calibration features {i}/{len(study.calibration)}")
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(study.out / "tables/candidate_calibration.csv", index=False)
    fit = table.loc[~table.date.isin(cutoff_dates)]
    if len(fit) < 20 or fit.target.nunique() < 2:
        if study.settings["mode"] != "smoke":
            raise ValueError("Insufficient calibration candidates for an honest scorer")
        structure_log("SMOKE ONLY: calibration is too small; use an identity scorer")
        return IdentityCandidateScorer(), 0.
    scorer = HistGradientBoostingRegressor(max_iter=60, max_leaf_nodes=7, min_samples_leaf=20,
                                          l2_regularization=1., random_state=study.settings["seed"])
    scorer.fit(fit[FEATURE_NAMES], fit.target)
    threshold_rows = []
    for cutoff in (0., .15, .3, .45, .6, .75):
        scores = []
        for record, labels, features in bundles.values():
            values = np.clip(scorer.predict(features[FEATURE_NAMES]), 0, 1) if len(features) else []
            keep = np.zeros(labels.max()+1, bool)
            keep[features.identity.to_numpy(dtype=int)] = np.asarray(values) >= cutoff
            selected = compact_labels(np.where(keep[labels], labels, 0))
            scores.extend(score_structure_labels(study, record, selected, "cutoff_calibration"))
        frame = pd.DataFrame(scores)
        pq = frame.groupby("image").pq.mean().mean()
        threshold_rows.append({"cutoff": cutoff, "calibration_pq": pq})
    sweep = pd.DataFrame(threshold_rows)
    cutoff = float(sweep.sort_values(["calibration_pq", "cutoff"], ascending=[False, True]).iloc[0].cutoff)
    sweep.to_csv(study.out / "tables/candidate_cutoff_sweep.csv", index=False)
    with (study.out / "models/candidate_scorer.pkl").open("wb") as stream:
        pickle.dump(scorer, stream)
    atomic_json(study.out / "models/candidate_scorer.json", {"signature": study.signature,
                "cutoff": cutoff, "fit_dates": sorted(set(fit.date)), "cutoff_dates": sorted(cutoff_dates),
                "features": FEATURE_NAMES, "evaluation_labels_used": False})
    return scorer, cutoff


class IdentityCandidateScorer:
    def predict(self, x):
        return np.ones(len(x))


def reproduce_historical_baseline(study, historical_root):
    historical_root = Path(historical_root)
    rows = []
    for r in study.evaluation:
        mask = cv2.imread(str(historical_root / "predictions" / (Path(r["name"]).stem+"_unet.png")), 0)
        if mask is None:
            raise FileNotFoundError("Historical prediction missing; set HISTORICAL_ROOT=None to omit this separate reference")
        labels = cv2.connectedComponents((mask > 0).astype(np.uint8), connectivity=8)[1]
        rows.extend(score_structure_labels(study, r, labels, "E0_historical_reference"))
    table = pd.DataFrame(rows)
    image = table.groupby(["experiment", "partition", "image", "date"], as_index=False)[STUDY_METRICS].mean()
    image.to_csv(study.out / "tables/E0_historical_reference_per_image.csv", index=False)
    expected = pd.read_csv(historical_root / "tables/metrics_per_image.csv")
    expected = expected.loc[expected.split.eq("val") & expected.method.eq("U-Net output"), ["image", "pq", "pixel_dice"]]
    check = image.merge(expected, on="image", suffixes=("_new", "_old"), validate="one_to_one")
    if len(check) != len(study.evaluation) or not np.allclose(check.pq_new, check.pq_old, atol=1e-10):
        raise AssertionError("Historical PQ reproduction failed")
    structure_log(f"Historical saved masks reproduced: PQ={image.pq.mean():.6f}")
    return image


def summarize_structure_study(study):
    paths = sorted((study.out / "tables").glob("E*_per_image.csv"))
    all_images = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    all_images.to_csv(study.out / "tables/all_experiments_per_image.csv", index=False)
    summary = all_images.groupby(["experiment", "partition"], as_index=False)[STUDY_METRICS].mean()
    evaluation = all_images.loc[all_images.partition.eq("evaluation")]
    control = evaluation.loc[evaluation.experiment.eq("E1_mask"), ["image", "pq"]].rename(columns={"pq": "baseline_pq"})
    deltas = []
    rng = np.random.default_rng(study.settings["seed"]+303)
    for arm, frame in evaluation.groupby("experiment"):
        if arm == "E0_historical_reference":
            continue
        paired = frame.merge(control, on="image", validate="one_to_one")
        values = paired.pq.to_numpy()-paired.baseline_pq.to_numpy()
        # Resample observation dates, retaining every image from each sampled date.
        groups = [g.pq.to_numpy()-g.baseline_pq.to_numpy() for _, g in paired.groupby("date")]
        draws = [np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]).mean()
                 for _ in range(2000)]
        lo, hi = np.quantile(draws, [.025, .975])
        deltas.append({"experiment": arm, "delta_pq_vs_E1": values.mean(), "delta_ci_low": lo, "delta_ci_high": hi})
    summary = summary.merge(pd.DataFrame(deltas), on="experiment", how="left")
    summary.to_csv(study.out / "tables/summary.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    scores = summary.loc[summary.partition.eq("evaluation")].sort_values("experiment")
    for ax, metric in zip(axes, ["pq", "pixel_dice", "spine_coverage"]):
        ax.bar(scores.experiment, scores[metric]); ax.set(title=metric, ylim=(0, 1))
        ax.tick_params(axis="x", rotation=60)
    fig.savefig(study.out / "figures/experiment_comparison.png", dpi=140)
    plt.show(); plt.close(fig)
    return summary


def structure_visual_comparison(study, count=2):
    for record in study.evaluation[:count]:
        image = cv2.imread(str(study.input_path(record)), 0)
        truth = study.base.ground_truth(record, record["image_ids"][0])
        union = np.logical_or.reduce(truth)
        yy, xx = np.nonzero(union)
        y0, y1 = max(0, int(yy.min())-60), min(2048, int(yy.max())+61)
        x0, x1 = max(0, int(xx.min())-60), min(2048, int(xx.max())+61)
        box = (slice(y0, y1), slice(x0, x1))
        fig, axes = plt.subplots(2, 4, figsize=(18, 10), constrained_layout=True)
        axes = axes.ravel()
        axes[0].imshow(image[box], cmap="gray"); axes[0].set_title("Normalized image")
        axes[1].imshow(image[box], cmap="gray"); axes[1].contour(union[box], levels=[.5], colors="lime", linewidths=.7)
        axes[1].set_title("First annotator; all annotators scored")
        for ax, arm in zip(axes[2:], [*ARMS, "E5_reconnection", "E6_candidate_scoring"]):
            with np.load(study.out / "postprocessing" / arm / (Path(record["name"]).stem+".npz")) as z:
                labels = z["labels"]
            ax.imshow(image[box], cmap="gray")
            ax.imshow(np.ma.masked_where(labels[box] == 0, labels[box]), cmap="nipy_spectral", alpha=.8)
            ax.set_title(arm)
        for ax in axes:
            ax.axis("off")
        fig.suptitle(record["name"]+" | evaluation, fixed filename order")
        fig.savefig(study.out / "figures" / (Path(record["name"]).stem+"_all_experiments.png"), dpi=140)
        plt.show(); plt.close(fig)


def run_structure_experiment(study, arm):
    model, device, history = train_structure_arm(study, arm)
    infer_structure_arm(study, arm, model, device)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    metrics = evaluate_structure_arm(study, arm)
    structure_head_preview(study, arm)
    return history, metrics


def structure_head_preview(study, arm):
    record = study.evaluation[0]
    annotation = max(study.base.annotations[record["image_ids"][0]], key=lambda a: a["area"])
    box, _ = annotation_crop(annotation)
    box = (slice(max(0, box[0].start-40), min(2048, box[0].stop+40)),
           slice(max(0, box[1].start-40), min(2048, box[1].stop+40)))
    prediction = load_structure_prediction(study, arm, record)
    with np.load(study.out / "postprocessing" / arm / (Path(record["name"]).stem+".npz")) as z:
        labels = z["labels"]
    image = cv2.imread(str(study.input_path(record)), 0)
    fig, axes = plt.subplots(1, 4, figsize=(17, 5), constrained_layout=True)
    axes[0].imshow(image[box], cmap="gray"); axes[0].set_title("Fixed annotation crop")
    axes[0].contour(seg_decode_gt(annotation, (2048, 2048))[box], levels=[.5], colors="lime")
    axes[1].imshow(prediction["mask"][0][box], cmap="magma", vmin=0, vmax=1); axes[1].set_title("Mask probability")
    axes[2].imshow(prediction["spine"][0][box], cmap="magma", vmin=0, vmax=1)
    axes[2].set_title("Spine probability" if arm != "E1_mask" else "Unsupervised spine head (control)")
    axes[3].imshow(labels[box], cmap="nipy_spectral"); axes[3].set_title("Native instance labels")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(arm+" | "+record["name"])
    fig.savefig(study.out / "figures" / (arm+"_heads.png"), dpi=140)
    plt.show(); plt.close(fig)
