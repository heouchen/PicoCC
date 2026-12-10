from colornet.augmentation.calibration_pool import CALIBRATION_SCOPE

DATASETS = {
    "Gehler-Shi": ("Canon1D", "Canon5D"),
    "Intel-TAU": ("Canon_5DSR", "Nikon_D810"),
    "NUS-8": (
        "Canon1DsMkIII",
        "Canon600D",
        "FujifilmXM1",
        "NikonD5200",
        "OlympusEPL6",
        "PanasonicGX1",
        "SamsungNX2000",
        "SonyA57",
    ),
    "cube+": ("Canon550D",),
}
MAIN = {"gehler_shi": "Gehler-Shi", "cube_plus": "cube+", "nus8": "NUS-8"}
NUS_CAMERAS = DATASETS["NUS-8"]
SUPPORTED_TASKS = frozenset(MAIN).union(f"nus8_cs_{camera}" for camera in NUS_CAMERAS)
SEED = 42


def validate_task(rows, task):
    roles = {role: task[role + "_indices"] for role in ("train", "validation", "evaluation")}
    if any(not indices or len(set(indices)) != len(indices) for indices in roles.values()):
        raise ValueError("Every task role needs nonempty, unique image indices.")
    if any(
        type(i) is not int or not 0 <= i < len(rows) for indices in roles.values() for i in indices
    ):
        raise ValueError("Invalid image index.")
    if any(
        set(roles[a]) & set(roles[b])
        for a, b in (("train", "validation"), ("train", "evaluation"), ("validation", "evaluation"))
    ):
        raise ValueError("Training/validation/evaluation image overlap.")
    target_cameras = set(task["test_cameras"])
    if task["protocol"] == "nus8_cs":
        if len(target_cameras) != 1 or not target_cameras <= set(NUS_CAMERAS):
            raise ValueError("CS requires exactly one named NUS test camera.")
        expected_target = {i for i, row in enumerate(rows) if row["camera"] in target_cameras}
        expected_source = set(range(len(rows))) - expected_target
        if task["name"] != "nus8_cs_" + next(iter(target_cameras)):
            raise ValueError("CS task name and held camera disagree.")
    elif task["name"] in MAIN and task["protocol"] == task["name"]:
        dataset = MAIN[task["name"]]
        if target_cameras != set(DATASETS[dataset]):
            raise ValueError("Wrong leave-one-dataset target cameras.")
        expected_target = {i for i, row in enumerate(rows) if row["dataset"] == dataset}
        expected_source = set(range(len(rows))) - expected_target
    else:
        raise ValueError("Unrecognized Table1 protocol.")
    if (
        set(roles["evaluation"]) != expected_target
        or set(roles["train"]) | set(roles["validation"]) != expected_source
    ):
        raise ValueError("Task dropped or introduced source/target images.")
    source_cameras = {rows[i]["camera"] for i in expected_source}
    if source_cameras & target_cameras:
        raise ValueError("Held camera leaked into source roles.")
    if {rows[i]["camera"] for i in roles["train"]} != source_cameras or {
        rows[i]["camera"] for i in roles["validation"]
    } != source_cameras:
        raise ValueError("Source camera coverage is incomplete.")
    calibration_scope = task.get("augmentation_calibration_scope", "source_train_modules_only")
    if calibration_scope == CALIBRATION_SCOPE:
        expected_calibrations = {row["camera"] for row in rows}
    elif calibration_scope == "source_train_modules_only":
        # Immutable historical image manifests keep their original declaration.
        expected_calibrations = source_cameras
    else:
        raise ValueError("Unknown augmentation calibration scope.")
    if set(task["augmentation_allowed_cameras"]) != expected_calibrations:
        raise ValueError("Augmentation calibration camera declaration differs from its protocol.")
    return True
