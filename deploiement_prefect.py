
from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    all_flow,
    train_flow,
    predict_flow,
    evaluate_flow,
    install_flow,
    clean_flow,
    code_flow,
)


if __name__ == "__main__":

    serve(
        # Tous les jours à 02:00, heure de Tunis
        all_flow.to_deployment(
            name="ml-pipeline-all",
            schedules=[
                Cron("0 2 * * *", timezone="Africa/Tunis")
            ],
        ),

        # Chaque lundi à 03:00, heure de Tunis
        train_flow.to_deployment(
            name="ml-pipeline-train",
            schedules=[
                Cron("0 3 * * 1", timezone="Africa/Tunis")
            ],
        ),

        # Toutes les heures, heure de Tunis
        predict_flow.to_deployment(
            name="ml-pipeline-predict",
            schedules=[
                Cron("0 * * * *", timezone="Africa/Tunis")
            ],
        ),

        # Deployments manuels, sans horaire
        evaluate_flow.to_deployment(
            name="ml-pipeline-evaluate"
        ),

        install_flow.to_deployment(
            name="ml-pipeline-install"
        ),

        clean_flow.to_deployment(
            name="ml-pipeline-clean"
        ),

        code_flow.to_deployment(
            name="ml-pipeline-code"
        ),
    )

