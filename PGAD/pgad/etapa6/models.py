"""Model variations for the last, targeted development batch."""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from ..advanced.models import ResidualLocal
from ..data import TARGET
from ..etapa5.protocol import fit_model as prior_fit
from ..last.models import Bundle, VacuumKernel, matrix
from ..models import WeightedCommittee


@dataclass
class LightCO2Deployment:
    """Equivalent evaluation of the two-sensor instant and causal classifiers."""

    instant: object
    temporal: object
    weights: np.ndarray
    threshold: float
    window: int
    task: str = "occupancy"

    @classmethod
    def from_frozen(cls, model):
        from ..etapa5.delivery_inference import AdditiveLogits

        instant,temporal=model.members
        if (instant.spec["view"] not in {"legacy","raw"} or instant.spec.get("take")!=[2,3]
            or instant.spec.get("loglight") or temporal.spec["view"]!="temporal"
            or temporal.spec.get("take")!=[2,3,11,12,16,17,21,22,26,27]
            or not all(isinstance(m.predictor,AdditiveLogits) and m.center is None for m in model.members)):
            raise ValueError("Frozen model uses a different sensor layout")
        return cls(instant.predictor,temporal.predictor,model.weights,model.threshold,temporal.spec["window"])

    def predict(self,frame,last_only=False):
        if last_only:
            frame=frame.iloc[-self.window:]
        current=np.column_stack((frame.Light.to_numpy(dtype=float),frame.CO2.to_numpy(dtype=float)))
        seconds=frame.date.to_numpy(dtype="datetime64[s]").astype(np.int64)
        delta=np.diff(seconds,prepend=seconds[0])
        steps=np.arange(len(current))
        start=np.maximum.accumulate(np.where((delta<=0)|(delta>90),steps,0))
        if last_only:
            steps,start,delta=steps[-1:],start[-1:],delta[-1:]
        index=np.maximum(start[:,None],steps[:,None]-np.arange(self.window-1,-1,-1))
        history=current[index]
        observations=current[steps]
        velocity=(observations-history[:,-2])/np.maximum(delta[:,None],1)*60
        stats=np.column_stack((observations,velocity,history.mean(1),history.std(1),observations-history[:,0]))
        return np.column_stack((self.instant.predict(observations),self.temporal.predict(stats))) @ self.weights

    def decide(self,frame,last_only=False):
        return self.predict(frame,last_only)>=self.threshold


class MaternVacuumKernel(VacuumKernel):
    def kernel(self, squared_distance):
        radius = np.sqrt(squared_distance) / self.spec["length"]
        if self.spec["vacuum_matern"] == 0.5:
            return np.exp(-radius)
        return (1 + radius + radius ** 2 / 3) * np.exp(-radius)


def fit_model(task, frame, spec, cfg, seed):
    if spec["model"] == "mix":
        members = [fit_model(task, frame, s, cfg, seed) for s in spec["members"]]
        return WeightedCommittee(task, members, weights=np.asarray(spec["weights"]))
    if "vacuum_matern" not in spec:
        return prior_fit(task, frame, spec, cfg, seed)
    raw = matrix(task, frame, spec)
    scale = StandardScaler().fit(raw)
    trend = make_pipeline(SplineTransformer(n_knots=spec["spline"], degree=3), Ridge(spec["trend"]))
    residual = ResidualLocal(trend, MaternVacuumKernel(spec), spec["residual_weight"])
    residual.fit(scale.transform(raw), frame[TARGET[task]].to_numpy())
    return Bundle(task, spec, residual, scale.mean_, scale.scale_)
