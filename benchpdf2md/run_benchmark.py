import datetime
import json
import os
import tempfile
import time
from pathlib import Path

import fire
import pandas as pd
from huggingface_hub import snapshot_download
from joblib import Parallel, delayed
from loguru import logger
from tqdm import tqdm
from vlmparse.converter_with_server import ConverterWithServer
from vlmparse.data_model.document import Document
from vlmparse.servers.utils import get_model_from_uri

from benchpdf2md.bench_tests.benchmark_tsts import BaselineTest, load_single_test
from benchpdf2md.create_dataset import create_dataset
from benchpdf2md.utils import bootstrap_and_format_results


def get_ds(
    in_folder: Path | str,
    filter_type: str | list[str] | None = None,
    filter_category: str | list[str] | None = None,
) -> pd.DataFrame:
    if in_folder == "pulseia/fr-bench-pdf2md":
        local_folder_path = snapshot_download(
            repo_id=in_folder,
            repo_type="dataset",
        )
        in_folder = local_folder_path
    logger.info(f"In folder: {in_folder}")

    ds = create_dataset(in_folder)

    if filter_type is not None:
        if isinstance(filter_type, str):
            filter_type = [filter_type]
        ds = ds[ds.type.isin(filter_type)]

    if filter_category is not None:
        assert (
            filter_category in ds.category.unique()
        ), f"Filter category {filter_category} not in dataset categories: {ds.category.unique()}"
        if isinstance(filter_category, str):
            filter_category = [filter_category]
        ds = ds[ds.category.isin(filter_category)]
    return ds


def get_previous_run(retry):
    previous_runs = sorted(os.listdir(retry))
    if len(previous_runs) > 0:
        return retry / previous_runs[-1]
    else:
        raise ValueError("No previous runs found, do not use the retrylast flag")


def process_and_run_benchmark(
    model: str | None = None,
    uri: str | None = None,
    retry: str | None = None,
    concurrency: int = 1,
    debug: bool = False,
    gpu: int = 2,
    regenerate: bool = False,
    in_folder: Path | str | None = None,
    save_folder: Path | str | None = None,
    retrylast: bool = False,
    dry_run: bool = True,
    filter_type: str | list[str] | None = None,
    filter_category: str | list[str] | None = None,
    dpi: int | None = None,
    port: int | None = None,
    with_vllm_server: bool = False,
    batch_parser: ConverterWithServer | None = None,
    completion_kwargs: dict | None = None,
    model_folder: str | None = None,
):
    if in_folder is None:
        in_folder = os.getenv("IN_FOLDER_FR_BENCHMARK", "pulseia/fr-bench-pdf2md")
    if save_folder is None:
        save_folder = os.getenv("OUT_FOLDER_FR_BENCHMARK", ".")

    in_folder = Path(in_folder)
    save_folder = Path(save_folder)

    ds = get_ds(in_folder, filter_type=filter_type, filter_category=filter_category)
    if uri is not None:
        model = get_model_from_uri(uri)

    if model is None:
        model = "gemini-2.5-flash-lite"

    if model_folder is None:
        model_folder = (
            model.split("/")[-1] + "_" + str(dpi)
            if dpi is not None
            else model.split("/")[-1]
        )
    try:
        if retrylast:
            retry = save_folder / model_folder
            retry = get_previous_run(retry)

        files = list(sorted(set(ds["pdf_path"])))
        if retry is None or regenerate:
            save_folder = Path(save_folder) / model_folder

            batch_parser_given_as_input = batch_parser is not None

            if batch_parser is None:
                batch_parser = ConverterWithServer(
                    model=model,
                    uri=uri,
                    gpus=str(gpu),
                    with_vllm_server=with_vllm_server,
                    concurrency=concurrency,
                    port=port,
                )
                batch_parser.start_server_and_client()

            if dry_run:
                logger.info("Dry run, converting first 3 files")
                batch_parser.parse(
                    files[:3],
                    out_folder=tempfile.mkdtemp(),
                    mode="document",
                    dpi=dpi,
                    debug=debug,
                    completion_kwargs=completion_kwargs,
                )

            tic = time.perf_counter()
            batch_parser.parse(
                files,
                out_folder=str(save_folder),
                mode="document",
                dpi=dpi,
                debug=debug,
                retrylast=retrylast,
            )
            save_folder = Path(batch_parser.get_out_folder())

            total_time = time.perf_counter() - tic
            logger.info(
                f"Time taken to convert {len(files)} files: {total_time:.2f} seconds"
            )

            if not batch_parser_given_as_input:
                batch_parser.stop_server()

        else:
            save_folder = Path(retry)
            total_time = None

    except Exception:
        raise

    run_and_save_benchmark(
        ds=ds,
        inference_folder=save_folder,
        save_folder=save_folder,
        debug=debug,
        total_time=total_time,
        model=model,
        dpi=dpi,
        concurrency=concurrency,
    )


def run_pb_benchmark(
    ds: pd.DataFrame,
    out_folder: Path,
    num_workers: int = -1,
):
    files = list(out_folder.rglob("*.zip"))
    stem_to_zip_path = {path.stem: path for path in files}
    pdf_to_zip = {}
    for pdf_path in ds.pdf_path.unique():
        if Path(pdf_path).stem not in stem_to_zip_path.keys():
            logger.warning(f"No zip document found for {pdf_path}")
            continue
        pdf_to_zip[Path(pdf_path).stem] = stem_to_zip_path[Path(pdf_path).stem]

    def worker(row):
        zip_path = pdf_to_zip.get(Path(row["pdf_path"]).stem)

        if zip_path is None:
            return [
                row
                | {
                    "result": False,
                    "explanation": f"No zip document found for {row['pdf_path']}",
                    "best_match_score": 0.0,
                    "document_processed": False,
                },
                dict(
                    result=False,
                    explanation=f"No zip document found for {row['pdf_path']}",
                    pdf=row["pdf_path"],
                    page=row["page"],
                    id=f"{Path(row['pdf_path']).stem}-baseline",
                    type="baseline",
                    category="baseline",
                ),
            ]
        doc = Document.from_zip(zip_path)
        md_text = doc.text
        tests_name = Path(doc.file_path).parent.name
        tests = [load_single_test(row)]

        tests.append(
            BaselineTest(
                pdf=row["pdf_path"],
                page=row["page"],
                id=f"{tests_name}-baseline",
                type="baseline",
                category="baseline",
            )
        )

        results = []

        for test in tests:
            passed, explanation, best_match_score = test.run(md_text)
            _dict = {
                "test_id": test.id,
                "result": passed,
                "explanation": explanation,
                "tests_name": tests_name,
                "pdf_path": str(doc.file_path),
                "doc_path": str(zip_path),
                "doc_latency": doc.latency,
                "page_latency": doc.pages[0].latency,
                "best_match_score": best_match_score,
                "document_processed": True,
            } | test.model_dump()

            results.append(_dict)

        return results

    results = Parallel(n_jobs=num_workers)(
        delayed(worker)(row) for row in tqdm(ds.to_dict(orient="records"))
    )

    df = pd.DataFrame([r for r in results for r in r])

    return df


def run_and_save_benchmark(
    ds: pd.DataFrame,
    inference_folder: Path,
    save_folder: Path,
    debug: bool = False,
    total_time: float | None = None,
    model: str | None = None,
    dpi: int | None = None,
    concurrency: int | None = None,
):
    try:
        df = run_pb_benchmark(ds, out_folder=inference_folder / "results")

        logger.info(
            f"Number of pages: {ds['pdf_path'].unique().shape[0]}, Number of tests: {len(ds)}"
        )
        if not debug:
            save_folder_test_results = (
                save_folder
                / "test_results"
                / datetime.datetime.now().strftime("%Y-%m-%dT%Hh%Mm%Ss")
            )
            save_folder_test_results.mkdir(parents=True, exist_ok=True)
        for col in ["type", "category"]:
            if col in df.columns:
                by_col_df = bootstrap_and_format_results(df, col, "result")
                logger.info(f"By {col}:\n{by_col_df}")
            if not debug:
                by_col_df.to_excel(save_folder_test_results / f"by_{col}.xlsx")

        logger.info("average result:")
        avg = df.loc[df.type != "baseline"]["result"].mean()
        logger.info(avg)

        if not debug:
            save_folder_test_results.mkdir(parents=True, exist_ok=True)
            df.to_parquet(save_folder_test_results / "test_results.parquet")

            with open(save_folder_test_results / "metrics.json", "w") as f:
                num_pages = len(df.pdf_path.unique())
                metrics = {
                    "total_time": total_time,
                    "num_pages": num_pages,
                    "num_doc_processed": int(
                        df.drop_duplicates(subset=["pdf_path", "document_processed"])[
                            "document_processed"
                        ].sum()
                    ),
                    "num_tests": len(df),
                    "avg_result": avg,
                    "avg_doc_latency": float(df["doc_latency"].mean())
                    if "doc_latency" in df.columns
                    else None,
                    "avg_page_latency": float(df["page_latency"].mean())
                    if "page_latency" in df.columns
                    else None,
                    "avg_time_per_page": total_time / num_pages
                    if total_time is not None
                    else None,
                    "dpi": dpi,
                    "concurrency": concurrency,
                    "model": model,
                }
                for k, v in df.groupby("category")["result"].mean().items():
                    metrics[f"{k}"] = v
                json.dump(metrics, f)

    except Exception:
        raise


def main():
    fire.Fire(process_and_run_benchmark)


if __name__ == "__main__":
    main()
