from fire import Fire
from vlmparse.converter_with_server import ConverterWithServer

from benchpdf2md.run_benchmark import process_and_run_benchmark


def main(
    gpu=0,
    save_folder="/mnt/projects/rag-pretraitement/data/docparser/benchmarks/fr-bench-pdf2md-preds5/",
    models=[
        "docling",
        "mineru25",  # OK
        "dotsocr",  # OK
        "gemini-3-flash-preview",  # OK
        "gemini-3-pro-preview",  # OK
        "gemini-2.5-flash-lite",  # OK
        "gpt-5.2",
        "gpt-5-mini",
        "nanonets/Nanonets-OCR2-3B",  # OK
        "olmocr-2-fp8",  # OK
        "deepseekocr",  # OK
        "hunyuanocr",
        "chandra",
        "lightonocr",
        "granite-docling",
        "lightonocr2",
        "mistral-ocr",
        "Qwen/Qwen3-VL-8B-Instruct",
        "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "paddleocrvl1.5",
        "deepseekocr2",
    ],
    concurrency=32,
    port=8056,
    dpis=[50, 75, 100, 150, 200],
    uri=None,
    debug=False,
    retrylast=False,
):
    for model in models:
        with ConverterWithServer(
            model=model,
            uri=uri,
            gpus=str(gpu),
            with_vllm_server=False,
            concurrency=concurrency,
            port=port,
        ) as batch_parser:
            for dpi in dpis:
                print(f"Benchmarking {model} with dpi {dpi}")
                try:
                    process_and_run_benchmark(
                        model=model,
                        dpi=dpi,
                        save_folder=save_folder,
                        concurrency=concurrency,
                        gpu=gpu,
                        port=port,
                        retrylast=retrylast,
                        uri=uri,
                        debug=debug,
                        batch_parser=batch_parser,
                    )
                except Exception as e:
                    print(f"Error running benchmark for {model} with dpi {dpi}: {e}")
                    if debug:
                        raise e
                    continue


if __name__ == "__main__":
    Fire(main)
