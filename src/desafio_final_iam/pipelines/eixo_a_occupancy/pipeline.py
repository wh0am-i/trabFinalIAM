"""Definição do pipeline Kedro (3 etapas: Prepare -> Optuna Tune -> Train & Eval) para o Eixo A."""

from kedro.pipeline import Pipeline, node, pipeline

from .nodes import prepare_eixo_a_data, train_eval_eixo_a, tune_eixo_a_optuna


def create_pipeline(**kwargs) -> Pipeline:
    return pipeline(
        [
            node(
                func=prepare_eixo_a_data,
                inputs=[
                    "occupancy_train_raw",
                    "occupancy_test1_raw",
                    "occupancy_test2_raw",
                    "params:test_size",
                    "params:random_state",
                    "params:reporting_dir",
                ],
                outputs="eixo_a_data_bundle",
                name="prepare_eixo_a_data_node",
                tags=["prepare", "eixo_a"],
            ),
            node(
                func=tune_eixo_a_optuna,
                inputs=[
                    "eixo_a_data_bundle",
                    "params:cv_folds",
                    "params:random_state",
                    "params:optuna",
                    "params:neural",
                    "params:mlflow",
                    "params:reporting_dir",
                ],
                outputs="eixo_a_best_params",
                name="tune_eixo_a_optuna_node",
                tags=["tune", "eixo_a"],
            ),
            node(
                func=train_eval_eixo_a,
                inputs=[
                    "eixo_a_data_bundle",
                    "eixo_a_best_params",
                    "params:cv_folds",
                    "params:random_state",
                    "params:neural",
                    "params:mlflow",
                    "params:reporting_dir",
                    "params:models_dir",
                ],
                outputs=["eixo_a_metrics_table", "eixo_a_summary"],
                name="train_eval_eixo_a_node",
                tags=["train", "eixo_a"],
            ),
        ]
    )
