from pydantic import BaseModel


class DatasetConfigIn(BaseModel):
    target_per_class: int


class SettingsIn(BaseModel):
    enforce_model_diversity: bool


class ClassifyIn(BaseModel):
    model_id: int
    global_id: str
    label: str
