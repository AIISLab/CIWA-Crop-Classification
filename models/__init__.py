from models.resnet50 import ResNet50

def create_model(model_name, model_params):
    if model_name == "resnet50":
        return ResNet50(**model_params)
    else:
        raise ValueError(f"Model {model_name} not found")