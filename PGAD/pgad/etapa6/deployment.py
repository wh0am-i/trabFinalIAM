"""Audit a smaller but algebraically equivalent post-freeze deployment export."""

import pickle

import numpy as np

from ..data import HOME, partition
from ..etapa5.protocol import read
from ..etapa5.release import measured
from ..experiment import file_hash
from ..io import atomic, save_json
from .models import LightCO2Deployment
from .search import ROOT


def verify(reference,export,frame,last_only=False):
    a,b=reference.predict(frame,last_only),export.predict(frame,last_only)
    np.testing.assert_allclose(a,b,atol=1e-12,rtol=0)
    np.testing.assert_array_equal(a>=reference.threshold,b>=export.threshold)
    return float(np.max(abs(a-b)))


def export_occupancy():
    task="occupancy"
    decision=read(ROOT/"decisao-validacao.json")["tasks"][task]
    frozen=decision["frozen"]
    source=HOME/"runs"/decision["run"]/task/"models"/(frozen["family"]+".pkl")
    assert file_hash(source)==frozen["model_sha256"]
    reference=pickle.loads(source.read_bytes())
    export=LightCO2Deployment.from_frozen(reference)
    dev=partition(task)
    proofs={name:verify(reference,export,frame)
            for name,frame in {"development":dev,**partition(task,final=True)}.items()}
    positions=np.linspace(0,len(dev)-1,512,dtype=int)
    proofs["single_reading_development"]=max(verify(reference,export,dev.iloc[max(0,i-export.window+1):i+1],True)
                                              for i in positions)
    path=ROOT/"implantacao/occupancy/entrega-equivalente.pkl"
    with atomic(path) as out:
        pickle.dump(export,out,protocol=5)
    runs=[measured(path,dev,task,export.window,35) for _ in range(3)]
    record=dict(parent_sha256=frozen["model_sha256"],sha256=file_hash(path),path=str(path.relative_to(HOME)),
                max_error=proofs,class_changes=0,runs=runs,
                benchmark=sorted(runs,key=lambda r:r["latency_p95_ms"])[1])
    save_json(ROOT/"implantacao/occupancy/entrega-equivalente.json",record)
    return record


if __name__=="__main__":
    print(export_occupancy(),flush=True)
