# fr-bench-pdf2md Benchmark

A benchmark inspired by the [AllenAI OLMo OCR benchmark](https://github.com/allenai/olmocr/tree/main/olmocr) to test the quality of PDF-to-Markdown conversion models for french documents.


The benchmark dataset is hosted on HuggingFace Hub at `pulseia/fr-bench-pdf2md` and can be automatically downloaded when running the benchmark.

## Installation

Ensure you have the required dependencies installed:

```bash
uv sync --all-extras
```

## Quick Start

### Running the Benchmark

The benchmark can be run using the `run_benchmark.py` script:

```bash
python -m vlmparse.benchpdf2md.run_benchmark \
    --model gemini-2.5-flash-lite \
    --in_folder pulseia/fr-bench-pdf2md \
    --save_folder ./benchmark_results
```

## Visualization

The benchmark includes a Streamlit app for interactive result visualization and test validation.

```bash
streamlit run vlmparse/benchpdf2md/st_visu_benchmark/app.py -- /path/to/benchmark/folder
```

The Streamlit app provides:

1. **Test Filtering**:
   - Filter by test type (present, absent, order, table)
   - Show only failed tests
   - Show only unverified tests

2. **Interactive Test Review**:
   - View original PDF page image
   - Toggle layout visualization
   - Compare expected vs. actual text with diff highlighting

3. **Test Management**:
   - Validate tests (mark as checked)
   - Reject incorrect tests
   - Edit test parameters
   - Run tests manually

## Procedure of benchmark creation

### Opinionated choices

- We focused on french documents.
- We did not include mathematical equations in the benchmark as these are language agnostic and already heavily tested in other benchmarks.
- We focused on difficult pages, such that the benchmark is difficult even for state of the art VLMs.
- We reduced strictness of the tests compared to the Olmocr benchmark to ensure that failure indicates a real problem with the transcription instead of a different choice of formatting.
- We included tests of graphics description even though most small VLM were not trained to do this as we believe this is a crucial missing capability.

### Document collection
We collected ~60000 french documents from the CCPDF dataset. Then we selected the most difficult pages to create the benchmark by doing the transcription with two VLMs and comparing the results (the largest edit distances were considered as the most difficult pages).

This led us to select these categories of pages:
- Pages with tiny text (the OCR is harder at low resolution)
- Pages with long text (VLMs struggle to generate long text without hallucinating or repeating themselves)
- Pages with multiple columns (the flow from one column to the next is not always respected)
- Pages with long tables (long tables are still difficult even for state of the art VLMs)
- Pages with manuscript text:
  - Some pages were downloaded from Gallica
  - Others from the CCPDF dataset.
- Forms filled with handwritten text.
- Pages with graphics from scientific papers or theses.

### Test generation
Different catagories of tests were generated with prompts specifically adapted to each category (using the scripts in the `scripts/generation_scripts` folder).

The tests were then manually reviewed and edited by a human annotator using the Streamlit app in (`vlmparse/benchpdf2md/st_visu_benchmark/app.py`).


## VLM inference:
We released a lightweight asynchronous library, `vlmparse`, to easily run VLM inference on documents and convert them to text formats such as Markdown.
The integration of VLMs in this library was validated on the published results of the olmocr benchmark.

Inference was done using 32 parallel threads on a single NVIDIA A100 GPU with 80GB of VRAM. We aknowledge that the throughput displayed in the results section may vary significantly depending on the hardware used, especially some models (olmocr) use fp8 quantization which is not supported on A100, therefore underestimating their throughput.


## Results
Among the noticeable results:
- Proprietary models are significantly better than small VLMs contrary to previous published results on other benchmarks.
- Gemini models tops the benchmark with a significant margin (a possible explanation is that these documents were seen during the training, but a similar difference is observed on handwritten forms never before released on the web).
- Performances mostly increase with dpi (which was not totally obvious considering the additionnal processing tokens required for larger images).
- Inference page throughput counter intuitively decreases with dpi up to 100 because of increased hallucinations (note the exact threshold is probably data dependent). Above 100 dpi, the throughput increases with dpi as expected.
- Most small vlms struggle on handwritten text.
- The main failure mode of small VLMs is long text generation which tends to end in a repetitive hallucination loop.
- dots ocr is rather slow among small vlms due to its large visual encoder but it still has the best results overall in contradiction with other benchmarks.

Per category results:
| model        |   baseline |    forms |   graphics |   handwritten |   long_table |   multicolumn |   tiny_text |
|:-------------|-----------:|---------:|-----------:|--------------:|-------------:|--------------:|------------:|
| deepseekocr  |   1        | 0.120275 |   0.368272 |     0.0121212 |    0.378788  |      0.618182 |    0.501956 |
| dotsocr      |   0.988009 | 0.350515 |   0.269122 |     0.0606061 |    0.624579  |      0.757576 |    0.760104 |
| mineru25     |   0.794861 | 0.103093 |   0.246459 |     0         |    0.0909091 |      0.163636 |    0.402868 |
| olmocr-2-fp8 |   0.999143 | 0.391753 |   0.356941 |     0.0969697 |    0.614478  |      0.763636 |    0.430248 |


## Credits

This benchmark is inspired by and adapted from the [AllenAI OLMo OCR benchmark](https://github.com/allenai/olmocr/tree/main/olmocr). The test framework, normalization logic, and evaluation methodology draw heavily from their excellent work on document parsing evaluation.
