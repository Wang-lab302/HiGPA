# HiGPA: HiMAP-seq Genetic Perturbation Atlas

## Overview

The **HiMAP-seq Genetic Perturbation Atlas (HiGPA)** is a genome-scale transcriptomic resource that systematically characterizes cellular responses to genetic perturbations by integrating arrayed siRNA-mediated gene knockdown with high-throughput HiMAP-seq technology.
 9,286 gene perturbations in the human breast cancer cell line MDA-MB-231.
This repository contains the R Markdown analysis workflows associated with the HiGPA study, encompassing data evaluation, preprocessing, quality control, genetic perturbation signature generation, and downstream biological analyses.


The repository currently contains 11 R Markdown files organized into three major analytical stages.

### 1. Data Evaluation, Preprocessing, and Quality Control

| Analysis file | Description |
|---|---|
| [01_Data_Evaluation.Rmd](./01_Data_Evaluation.Rmd) | Evaluation of the quantitative characteristics and overall quality of the transcriptomic dataset. |
| [02_Data_Import.Rmd](./02_Data_Import.Rmd) | Import, integration, and organization of transcriptomic data and associated sample metadata. |
| [03_Batch_Effect_Correction.Rmd](./03_Batch_Effect_Correction.Rmd) | Assessment and correction of batch-associated variation in transcriptomic profiles. |
| [04_Sample_Filtering.Rmd](./04_Sample_Filtering.Rmd) | Sample-level quality control and filtering of transcriptomic profiles. |
| [05_Replicate_Reproducibility.Rmd](./05_Replicate_Reproducibility.Rmd) | Assessment of reproducibility and consistency. |

### 2. Genetic Perturbation Signature Generation

| Analysis file | Description |
|---|---|
| [06_Differential_Expression_Analysis.Rmd](./06_Differential_Expression_Analysis.Rmd) | Identification of differentially expressed genes and characterization of transcriptional responses induced by individual gene knockdowns. |
| [07_Knockdown_Efficiency.Rmd](./07_Knockdown_Efficiency.Rmd) | Quantification and systematic assessment of on-target gene knockdown efficiency. |
| [08_High_Confidence_Perturbations.Rmd](./08_High_Confidence_Perturbations.Rmd) | Identification of high-confidence genetic perturbations based on knockdown efficiency and the magnitude of transcriptional responses. |

### 3. Downstream Biological Applications

| Analysis file | Description |
|---|---|
| [09_Gene_Regulatory_Network.Rmd](./09_Gene_Regulatory_Network.Rmd) | Reconstruction and characterization of genome-scale gene regulatory networks and regulatory relationships. |
| [10_Gene_Functional_Annotation.Rmd](./10_Gene_Functional_Annotation.Rmd) | Systematic pathway-level analysis of genetic perturbation signatures and functional characterization of poorly annotated genes. |
| [11_Drug_Target_Discovery.Rmd](./11_Drug_Target_Discovery.Rmd) | Integration of genetic and chemical perturbation signatures for systematic identification and prioritization of candidate drug–target associations. |


## Getting Started

### Download the repository

Clone the repository using Git:

```bash
git clone https://github.com/Wang-lab302/HiGPA.git
cd HiGPA
```

Alternatively, download the repository directly from GitHub by selecting **Code > Download ZIP**.

### Software requirements

The computational workflows in this repository are implemented in R and provided as R Markdown (.Rmd) files.

The following software is recommended:

- R
- RStudio or an equivalent R development environment
- R Markdown
- Required R and Bioconductor packages specified in the individual analysis files

Information on software packages, statistical methods, and analysis parameters is provided in the corresponding analysis files and manuscript methods.

### Reproducing the analyses

To reproduce the analyses:

1. Download the required transcriptomic datasets, sample metadata, and relevant external reference datasets.
2. Install the software packages and dependencies required by the corresponding analysis workflows.
3. Configure the input and output paths in the R Markdown files according to your local computational environment.
4. Execute the relevant analysis workflows according to their data dependencies.

The numerical prefixes of the filenames indicate the general organization of the computational workflows.

## Code Availability

The R Markdown analysis workflows associated with the HiGPA study are available in this GitHub repository:

https://github.com/Wang-lab302/HiGPA

## Citation

If you use the HiGPA resource, associated datasets, or computational analysis code in your research, please cite the associated manuscript.

Full citation information and DOI will be provided upon publication.

## Contact

For questions regarding the HiGPA resource, data availability, or computational analyses, please contact the corresponding authors of the associated manuscript.

Technical questions, suggestions, and feedback can also be submitted through [GitHub Issues](https://github.com/Wang-lab302/HiGPA/issues).

## License

License information will be provided upon finalization of the code distribution policy.
