"""Equivalent CPU export paths for logistic and spline-residual models."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline


@dataclass
class OnnxDecision:
    graph: bytes
    _session: object = None

    @classmethod
    def from_coefficients(cls, coef, offset):
        from onnx import TensorProto, checker, helper, numpy_helper

        inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, len(coef)])]
        outputs = [helper.make_tensor_value_info("p", TensorProto.FLOAT, [None, 1])]
        arrays = [numpy_helper.from_array(np.asarray(coef,dtype=np.float32)[:,None],"weight"),
                  numpy_helper.from_array(np.asarray([offset],dtype=np.float32),"bias")]
        nodes = [helper.make_node("MatMul", ["x","weight"], ["dot"]),
                 helper.make_node("Add", ["dot","bias"], ["logit"]),
                 helper.make_node("Sigmoid", ["logit"], ["p"])]
        graph = helper.make_graph(nodes,"PGADLogit",inputs,outputs,arrays)
        model = helper.make_model(graph,opset_imports=[helper.make_opsetid("",17)],ir_version=9)
        checker.check_model(model)
        return cls(model.SerializeToString())

    def __getstate__(self):
        return {"graph":self.graph,"_session":None}

    def predict(self, x):
        if self._session is None:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            self._session = ort.InferenceSession(self.graph,sess_options=options,
                                                 providers=["CPUExecutionProvider"])
        return self._session.run(["p"],{"x":np.ascontiguousarray(x,dtype=np.float32)})[0][:,0]


@dataclass
class SplineTrend:
    splines: list
    intercept: float

    @classmethod
    def from_pipeline(cls, pipe):
        transformer, ridge=(step[1] for step in pipe.steps)
        coefficient=np.ravel(ridge.coef_)
        position=0
        curves=[]
        for spline in transformer.bsplines_:
            count=spline.c.shape[1]
            end=position+count
            weights=spline.c @ coefficient[position:end]
            curves.append(BSpline(spline.t,weights,spline.k,extrapolate=False))
            position=end
        if position!=len(coefficient):
            raise ValueError("Incompatible spline expansion")
        return cls(curves,float(ridge.intercept_))

    def predict(self,x):
        out=np.full(len(x),self.intercept)
        for i,spline in enumerate(self.splines):
            size=len(spline.t)-spline.k-1
            values=np.clip(x[:,i],spline.t[spline.k],spline.t[size])
            out += spline(values)
        return out
