# fr-bench-pdf2md Benchmark

<div align="center">

[[📜 arXiv]](https://arxiv.org/abs/2602.11960) | [[Dataset (🤗Hugging Face)]](https://huggingface.co/datasets/pulsia/fr-bench-pdf2md) | [[pypi]](https://pypi.org/project/vlmparse/) | [[vlmparse]](https://github.com/ld-lab-pulsia/vlmparse) | [[Benchmark]](https://github.com/ld-lab-pulsia/benchpdf2md) | [[Leaderboard]](https://huggingface.co/spaces/pulsia/fr-bench-pdf2md)

</div>

fr-bench-pdf2md is a benchmark and dataset for evaluating PDF-to-Markdown conversion with vision–language models on challenging French documents. It is designed for practitioners who need reliable document parsing as a front-end to RAG and other LLM pipelines, where the quality of the Markdown (structure + content) matters more than exact character-level formatting.

Inspired by the [AllenAI OLMo OCR benchmark](https://github.com/allenai/olmocr/tree/main/olmocr), fr-bench-pdf2md follows a unit-test style evaluation: each page is associated with a small set of machine-checkable tests that verify text presence/absence, reading order, and table structure. This makes failures easy to diagnose while avoiding over-penalizing harmless formatting differences.

The dataset focuses on *difficult* French pages selected from ~60k documents (CCPDF and Gallica) by comparing discrepant VLM transcriptions. It covers:
- tiny text and long, dense articles
- multi-column layouts and long tables
- mixed printed/handwritten documents and forms
- graphics-rich scientific pages

The benchmark dataset is hosted on HuggingFace Hub at `pulsia/fr-bench-pdf2md` and can be automatically downloaded when running the benchmark.

### Benchmark results summary
![Benchmark Results](figures/barplot_results.png)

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
- We reduced strictness of the tests compared to the Olmocr benchmark to ensure that failure indicates a real problem with the transcription instead of an arbitrary choice of formatting.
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
- Gemini models tops the benchmark with a significant margin (a possible explanation is that these documents were seen during the training, but a similar difference is observed on handwritten forms never before released on the web).
- Inference page throughput counter intuitively decreases with dpi up to 100 because of increased hallucinations (note the exact threshold is probably data dependent). Above 100 dpi, the throughput increases with dpi as expected.
- Most small vlms struggle on handwritten text.
- The main failure mode of small VLMs is long text generation which tends to end in a repetitive hallucination loop.
- chandra is rather slow among small vlms but has the best results overall.

Per category results:
| hf_model                         |   baseline |   forms |   graphics |   handwritten |   long_table |   multicolumn |   tiny_text | Time per page [s]   |   All categories |
|:---------------------------------|-----------:|--------:|-----------:|--------------:|-------------:|--------------:|------------:|:--------------------|-----------------:|
| gemini-3-pro-preview             |      0.965 |   0.725 |      0.773 |         0.6   |        0.813 |         0.867 |       0.831 |                     |            0.786 |
| gemini-3-flash-preview           |      0.964 |   0.684 |      0.734 |         0.582 |        0.828 |         0.867 |       0.804 |                     |            0.755 |
| datalab-to/chandra               |      0.996 |   0.375 |      0.748 |         0.212 |        0.722 |         0.794 |       0.765 | 4.290               |            0.664 |
| gpt-5.2                          |      0.998 |   0.481 |      0.802 |         0.206 |        0.732 |         0.739 |       0.535 |                     |            0.602 |
| gpt-5-mini                       |      1     |   0.416 |      0.816 |         0.182 |        0.66  |         0.77  |       0.506 |                     |            0.574 |
| rednote-hilab/dots.ocr           |      0.988 |   0.351 |      0.269 |         0.079 |        0.628 |         0.782 |       0.765 | 2.432               |            0.547 |
| lightonai/LightOnOCR-2-1B        |      0.99  |   0.357 |      0.326 |         0.127 |        0.64  |         0.806 |       0.671 | 1.207               |            0.542 |
| allenai/olmOCR-2-7B-1025-FP8     |      0.999 |   0.392 |      0.357 |         0.127 |        0.614 |         0.764 |       0.438 | 1.107               |            0.461 |
| mistral-ocr-latest               |      0.993 |   0.388 |      0.286 |         0.17  |        0.444 |         0.733 |       0.6   |                     |            0.459 |
| tencent/HunyuanOCR               |      0.978 |   0.251 |      0.278 |         0.036 |        0.372 |         0.727 |       0.671 | 4.467               |            0.419 |
| lightonai/LightOnOCR-1B-1025     |      0.996 |   0.216 |      0.297 |         0.012 |        0.406 |         0.673 |       0.602 | 1.085               |            0.418 |
| gemini-2.5-flash-lite            |      0.97  |   0.388 |      0.422 |         0.127 |        0.205 |         0.588 |       0.589 |                     |            0.397 |
| PaddleOCR-VL-1.5                 |      0.961 |   0.206 |      0.278 |         0.012 |        0.125 |         0.673 |       0.714 | 4.056               |            0.381 |
| deepseek-ai/DeepSeek-OCR         |      1     |   0.124 |      0.368 |         0.012 |        0.382 |         0.63  |       0.506 | 0.893               |            0.377 |
| deepseek-ai/DeepSeek-OCR-2       |      0.991 |   0.096 |      0.278 |         0     |        0.281 |         0.382 |       0.284 | 1.470               |            0.242 |
| opendatalab/MinerU2.5-2509-1.2B  |      0.795 |   0.1   |      0.246 |         0     |        0.093 |         0.236 |       0.405 | 0.898               |            0.222 |
| ibm-granite/granite-docling-258M |      0.877 |   0.031 |      0.187 |         0.006 |        0.067 |         0.333 |       0.18  | 1.197               |            0.128 |
| docling                          |      0.999 |   0.031 |      0.119 |         0     |        0.195 |         0.055 |       0.138 | 3.359               |            0.119 |


## Credits

This work was realised by members of [Probayes](https://www.probayes.com/) and [OpenValue](https://openvalue.co/), two subsidiaries of La Poste.

The benchmark design and implementation are inspired by and adapted from the [AllenAI OLMo OCR benchmark](https://github.com/allenai/olmocr/tree/main/olmocr) / olmocr-bench. Our test framework, normalization logic, and a significant portion of the evaluation code draw heavily from their excellent work on document parsing evaluation.

This benchmark used documents provided by Gallica under a restricted use:
> La réutilisation non commerciale des documents de la Bibliothèque nationale de France est libre et gratuite dans le respect de la mention de source : « Bibliothèque nationale de France ou BnF ». La réutilisation commerciale de ces contenus est payante et fait l'objet d'une licence. Est entendue par réutilisation commerciale la revente de contenus sous forme de produits élaborés ou de fourniture de service. Les chercheurs sont exonérés de toute redevance dans le cadre de leurs publications à caractère scientifique et académique. Pour toute réutilisation commerciale ou question sur les conditions d’utilisation des documents de la BnF, merci de contacter : utilisation.commerciale@bnf.fr