from colornet.augmentation.cross_camera import CrossCameraAugmentor
from colornet.data.execution import ExperimentDataset
from colornet.data.store import FrozenStore
from colornet.data.nus import OriginalNUSInputs


class BaselineData:
    def __init__(self, config):
        self.config = config
        self.store = FrozenStore(config.data_cache)
        self.nus = (
            OriginalNUSInputs(config.nus_manifest, config.nus_raw_root)
            if config.architecture == "hybridcc"
            else None
        )
        self.calibrations = config.calibrations()

    def dataset(self, role):
        task = self.config.task
        augmentor = None
        if role == "train":
            indices = self.store.tasks[task]["train_indices"]
            cameras = {self.store.rows[i]["camera"] for i in indices}
            augmentor = CrossCameraAugmentor(
                self.calibrations,
                cameras,
                self.config.recipe.pure_camera_probability,
                physical_endpoints=self.config.recipe.physical_endpoints,
            )
        return ExperimentDataset(
            self.store,
            task,
            role,
            self.calibrations,
            self.nus,
            augmentor,
            physical_endpoints=self.config.recipe.physical_endpoints,
            scene_pairs=role == "train" and self.config.recipe.virtual_scene_variance_weight > 0,
        )
