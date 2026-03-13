1. Post-processing
<img width="1551" height="474" alt="image" src="https://github.com/user-attachments/assets/7dbe589c-c13f-4d0a-b00a-c9b310028830" />
The scripts in the Post-processing directory are used for preprocessing PSM data based on AlphaPeptDeep:
a. Generate AlphaPeptDeep input tables from MGF files (peptide_parser.py)
b. Generate theoretical spectra for peptides
c. Calculate the similarity between experimental and theoretical spectra, save spectra with similarity greater than 0.8 as new MGF files (filter_by_similarity.py)
