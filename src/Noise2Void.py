from careamics.careamist import CAREamist
from careamics.config import create_n2v_config

import os

class Noise2Void:
    def __init__(self):
        # creates a configuration
        self.config = create_n2v_config(
            experiment_name="n2v_training",
            data_type="array",  
            axes="YX",
            patch_size=[64, 64],
            batch_size=8,
            num_epochs=30,
            # augmentations = [] - disables but we can have some like a flip or rotation
        )

        # instantiate a careamist
        if os.path.isfile("noise2void_run/checkpoints/n2v_training_0/n2v_training_last.ckpt"):
            print("load")
            self.careamist = CAREamist(
                checkpoint_path="noise2void_run/checkpoints/n2v_training_0/n2v_training_last.ckpt",
                work_dir="noise2void_run",
            )
        else:
            self.careamist = CAREamist(
                self.config,
                work_dir="noise2void_run",
            ) # can mask out zero regions with filtering_mask

    def train(self, train_data):
        # train the model
        self.careamist.train(train_data=train_data)

    def predict(self, pred_data):
        # once trained, predict
        predictions, sources = self.careamist.predict(
            pred_data=pred_data
        )
        return predictions, sources