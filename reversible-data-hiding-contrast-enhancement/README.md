# Reversible Data Hiding with Automatic Contrast Enhancement

MATLAB code of a reversible data hiding (RDH) method that also improves the contrast of the image.

**Paper:** S. Mansouri, H. Khaleghi Bizaki, and M. Fakhredanesh, "Reversible data hiding with automatic contrast enhancement using two-sided histogram expansion," *Journal of Visual Communication and Image Representation*, vol. 81, article 103359, 2021. [DOI: 10.1016/j.jvcir.2021.103359](https://doi.org/10.1016/j.jvcir.2021.103359)

## Method

The data is embedded in two peak bins of the histogram, one on each side. The bins on the outer sides with few pixels give the space for shifting the histogram. The original image can be recovered after the data is extracted.

The method is compared with RDHCE, ACERDH and BP-ACERDH.

## Files

| Folder | Content |
| --- | --- |
| `proposed-method/` | Two-sided histogram method: embedding, extraction, BOSSBase and Kodak tests |
| `baselines/ACERDH/` | ACERDH: embedding, extraction, BOSSBase and Kodak tests |
| `baselines/BP-ACERDH/` | BP-ACERDH: embedding, BOSSBase and Kodak tests |
| `baselines/RDHCE/` | RDHCE: single-round and multi-round embedding, extraction, BOSSBase and Kodak tests |

## Images

The images are not included.

- **BOSSBase 1.01:** 620 grayscale images, 512 × 512, files `1.pgm`, `2.pgm`, ...
- **Kodak Lossless True Color Image Suite:** 24 images, 512 × 768, converted to grayscale, files `kodim1.png`, `kodim2.png`, ...

## Running

MATLAB with the functions `psnr`, `ssim`, `rgb2gray`, `entropy`, `de2bi` and `bi2de` is needed. Set these paths in the scripts:

| Path | Content |
| --- | --- |
| `PATH_TO_BOSSBASE_DIRECTORY` | BOSSBase images |
| `PATH_TO_KODAK_DIRECTORY` | Kodak images |
| `PATH_TO_DATA2_MAT_FILE` | message bits (variable `data`) |
| `PATH_TO_DATA_MAT_FILE` | `data.mat` |

`BNum.mat`, `NCapa.mat` and the stego images are read from the MATLAB working folder.

## Citation

```bibtex
@article{mansouri2021reversible,
  title={Reversible data hiding with automatic contrast enhancement using two-sided histogram expansion},
  author={Mansouri, Saeideh and Khaleghi Bizaki, Hossein and Fakhredanesh, Mohammad},
  journal={Journal of Visual Communication and Image Representation},
  volume={81},
  pages={103359},
  year={2021},
  doi={10.1016/j.jvcir.2021.103359}
}
```
