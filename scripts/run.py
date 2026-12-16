import argparse

from src.agents import AgentName, build_agent
from src.core import Settings
from src.experiments import Cache, Experiment, HotpotQAEvaluator, ResultsWriter, Runner
from src.hotpotqa import HotpotQADataset

EXPERIMENTS = [
    Experiment(
        experiment_name="zero_shot",
        agent=AgentName.ZERO_SHOT,
    ),
    Experiment(
        experiment_name="single_hop",
        agent=AgentName.SINGLE_HOP,
    ),
    Experiment(
        experiment_name="bm25_single_hop",
        agent=AgentName.BM25_SINGLE_HOP,
        parameters={"k": 10},
    ),
    Experiment(
        experiment_name="multi_hop",
        agent=AgentName.MULTI_HOP,
        parameters={"use_bridge_entity": True, "num_hops": 2, "paragraphs_per_hop": 1},
    ),
    Experiment(
        experiment_name="multi_hop_no_bridge",
        agent=AgentName.MULTI_HOP,
        parameters={"use_bridge_entity": False, "num_hops": 2, "paragraphs_per_hop": 1},
    ),
    Experiment(
        experiment_name="bm25_multi_hop",
        agent=AgentName.BM25_MULTI_HOP,
        parameters={"k": 10, "use_bridge_entity": True, "num_hops": 2, "paragraphs_per_hop": 1},
    ),
    Experiment(
        experiment_name="bm25_multi_hop_no_bridge",
        agent=AgentName.BM25_MULTI_HOP,
        parameters={"k": 10, "use_bridge_entity": False, "num_hops": 2, "paragraphs_per_hop": 1},
    ),
]


def main(experiment_name: str, num_predictions: int | None = None, num_workers: int = 1) -> None:
    experiment = next(
        experiment for experiment in EXPERIMENTS
        if experiment.experiment_name == experiment_name
    )

    settings = Settings()
    dataset = HotpotQADataset(settings.DATASET_PATH)

    evaluator = HotpotQAEvaluator(dataset)
    cache = Cache(settings.RESULTS_PATH / "cache" / f"{experiment.experiment_name}.jsonl")
    writer = ResultsWriter(experiment=experiment, output=settings.RESULTS_PATH)

    agent = build_agent(experiment.agent, experiment.parameters, settings)
    
    runner = Runner(dataset, agent, cache=cache, num_workers=num_workers)
    predictions = runner.run(num_predictions)
    if runner.failed:
        print(f"{len(runner.failed)} questions failed and were scored as empty answers: {runner.failed}")

    predictions_path = writer.write_predictions(predictions)
    print(f"Saved predictions to {predictions_path}")

    result = evaluator.evaluate(predictions)

    per_questions_path = writer.write(result, agent, failed=runner.failed)
    print(f"Saved per-question results to {per_questions_path}")

    if not runner.failed:
        cache.path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run HotpotQA experiments")
    parser.add_argument("--experiment",type=str, required=True, choices=[exp.experiment_name for exp in EXPERIMENTS], help="Experiment to run")
    parser.add_argument("--n", type=int, help="Number of questions to run")
    parser.add_argument("--workers",type=int, default=1, help="Questions answered in parallel")

    args = parser.parse_args()
    main(experiment_name=args.experiment, num_predictions=args.n, num_workers=args.workers)
