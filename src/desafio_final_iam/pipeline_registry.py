"""Registro de pipelines do projeto Kedro (completo, por eixo, ou apenas busca/treino)."""

from kedro.pipeline import Pipeline

from desafio_final_iam.pipelines import eixo_a_occupancy, eixo_b_ccpp


def register_pipelines() -> dict[str, Pipeline]:
    eixo_a = eixo_a_occupancy.create_pipeline()
    eixo_b = eixo_b_ccpp.create_pipeline()
    full = eixo_a + eixo_b
    return {
        "eixo_a": eixo_a,
        "eixo_b": eixo_b,
        "tune_all": full.only_nodes_with_tags("prepare", "tune"),
        "train_all": full.only_nodes_with_tags("prepare", "train"),
        "__default__": full,
    }
