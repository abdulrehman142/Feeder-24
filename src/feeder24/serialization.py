"""Read trusted local model artifacts, including snapshots from the pre-package layout."""
import pickle
class ModelUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        if module in ['experiment_models','advanced_features','pipeline','optimizer']:module='feeder24.'+module
        return super().find_class(module,name)
def load_artifact(path):
    with open(path,'rb') as stream:return ModelUnpickler(stream).load()
