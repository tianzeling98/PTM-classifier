# Post-processing
The scripts in the Post-processing directory are used for post-processing PSM data based on AlphaPeptDeep:<br>
<img width="1551" height="474" alt="image" src="https://github.com/user-attachments/assets/7dbe589c-c13f-4d0a-b00a-c9b310028830" />

1. Generate AlphaPeptDeep input tables from MGF files (peptide_parser.py)<br>
2. Generate theoretical spectra for peptides<br>
3. Calculate the similarity between experimental and theoretical spectra, save spectra with similarity greater than 0.8 as new MGF files (filter_by_similarity.py)<br>
Detailed commands are in record.txt

# PTM classifier<br>
This folder contains a PTM detection model used to determine whether an input spectrum contains post-translational modifications. This model serves as a downstream task in my PhD research.
<img width="1212" height="469" alt="image" src="https://github.com/user-attachments/assets/aa5a5215-0dcf-4dff-81aa-3b21e54076fb" />
Building on this model, I experimented with a new encoding method. The implementation can be found in: <br>
PTM_classifier/denovo/transformers.py(specifically in the SmileEncoder class.)<br>
The model can be trained with the following command:<br>
        
        python run_ptmdetect.py --mode train
        --peak_path "/code/PTM_classifier_Mann/train_filtered.mgf"
        --peak_path_val "/code/PTM_classifier_Mann/test_nooverlap.mgf" \
        --output exp_sincos_2/log \
        --config config.yaml \
        --encoder_lr 0.00001 \
        --encoder_type 1
        
The --encoder_type argument controls the encoding method: 0 is Sinusoidal / cosinusoidal encoding,1 is The new encoding method shown in the figure.<br>

This encoder converts continuous m/z and intensity values into discrete integers. It splits the m/z value into its integer and fractional parts and scales the intensity by 1000 (splits the intensity the same way as m/z does not work). These three discrete components are then embedded separately using learned embedding dictionaries and concatenated before being projected to the desired output dimensionality.<br>

## Results for new encoding strategy
<img width="1412" height="250" alt="image" src="https://github.com/user-attachments/assets/f95ad1b3-f5dd-48c2-a699-3789fa299ad3" />
It should be noted that, due to time constraints, no validation set was held out for hyperparameter tuning of the two models (or strategies). Instead, the dataset was split only into training and test sets. The models were trained using the same hyperparameters selected empirically, and their performance was evaluated at the epoch corresponding to the lowest test loss.
