from fire import Fire
from vlmparse.converter_with_server import ConverterWithServer

from benchpdf2md.run_benchmark import process_and_run_benchmark


def main(
    gpu=0,
    save_folder="/mnt/projects/rag-pretraitement/data/docparser/benchmarks/fr-bench-pdf2md-experiments/temperature/",
    models=[
        # "docling",
        # "mineru25",  # OK
        # "dotsocr",  # OK
        # "gemini-3-flash-preview",  # OK
        # "gemini-3-pro-preview",  # OK
        # "gemini-2.5-flash-lite",  # OK
        "gpt-5.2",
        # "gpt-5-mini",
        # "nanonets/Nanonets-OCR2-3B",  # OK
        # "olmocr-2-fp8",  # OK
        # "deepseekocr",  # OK
        # "hunyuanocr",
        # "paddleocrvl",
        # "chandra",
        # # "lightonocr",
        # # "granite-docling",
        # "lightonocr2",
        # "mistral-ocr",
        # "Qwen/Qwen3-VL-8B-Instruct",
        # "mistralai/Ministral-3-8B-Instruct-2512-BF16"
        # "Qwen/Qwen3-VL-8B-Thinking"
    ],
    concurrency=32,
    port=8056,
    temperatures=[0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
    reasoning_effort=["none", "low", "medium", "high"],
    loop_key="temperature",
    uri=None,
    debug=False,
    retrylast=False,
):
    for model in models:
        with_vllm_server = model in [
            "Qwen/Qwen3-VL-8B-Instruct",
            "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        ]
        with ConverterWithServer(
            model=model,
            uri=uri,
            gpus=str(gpu),
            provider="registry" if with_vllm_server else "hf",
            concurrency=concurrency,
            port=port,
        ) as batch_parser:
            if loop_key == "reasoning_effort":
                values = reasoning_effort
            elif loop_key == "temperature":
                values = temperatures
            else:
                raise ValueError(f"Unknown loop_key: {loop_key}")
            for val in values:
                # for temperature in temperatures:
                print(f"Benchmarking {model} with {loop_key} {val}")
                try:
                    process_and_run_benchmark(
                        model=model,
                        dpi=200,
                        save_folder=save_folder,
                        concurrency=concurrency,
                        gpu=gpu,
                        port=port,
                        retrylast=retrylast,
                        uri=uri,
                        debug=debug,
                        batch_parser=batch_parser,
                        completion_kwargs={loop_key: val},
                        model_folder=model.split("/")[-1] + f"_{loop_key}_" + str(val),
                    )
                except Exception as e:
                    print(
                        f"Error running benchmark for {model} with {loop_key} {val}: {e}"
                    )
                    if debug:
                        raise e
                    continue


if __name__ == "__main__":
    Fire(main)
