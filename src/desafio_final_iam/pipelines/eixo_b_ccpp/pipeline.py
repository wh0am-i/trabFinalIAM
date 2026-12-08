"""Definição do pipeline Kedro (3 etapas: Prepare -> Optuna Tune -> Train & Eval) para o Eixo B."""

from kedro.pipeline import Pipeline, node, pipeline

from .nodes import prepare_eixo_b_data, train_eval_eixo_b, tune_eixo_b_optuna


def create_pipeline(**kwargs) -> Pipeline:
    return pipeline(
        [
            node(
                func=prepare_eixo_b_data,
                inputs=[
                    "ccpp_raw",
                    "params:test_size",
                    "params:random_state",
                    "params:reporting_dir",
                ],
                outputs="eixo_b_data_bundle",
                name="prepare_eixo_b_data_node",
                tags=["prepare", "eixo_b"],
            ),
            node(
                func=tune_eixo_b_optuna,
                inputs=[
                    "eixo_b_data_bundle",
                    "params:cv_folds",
                    "params:random_state",
                    "params:optuna",
                    "params:neural",
                    "params:mlflow",
                    "params:reporting_dir",
                ],
                outputs="eixo_b_best_params",
                name="tune_eixo_b_optuna_node",
                tags=["tune", "eixo_b"],
            ),
            node(
                func=train_eval_eixo_b,
                inputs=[
                    "eixo_b_data_bundle",
                    "eixo_b_best_params",
                    "params:cv_folds",
                    "params:random_state",
                    "params:neural",
                    "params:mlflow",
                    "params:reporting_dir",
                    "params:models_dir",
                ],
                outputs=["eixo_b_metrics_table", "eixo_b_summary"],
                name="train_eval_eixo_b_node",
                tags=["train", "eixo_b"],
            ),
        ]
    )
