"""Filter PSMs with low similarity with theoritical spectrum"""

import os
import argparse
import numpy as np
import pandas as pd
from pyteomics import mgf
from typing import Dict, Tuple, Iterator, Any

# Import the gsp function from the user's existing similarity.py module
try:
    from similarity import gsp
except ImportError:
    raise ImportError("Could not import 'gsp' from 'similarity.py'. Ensure it is in the same directory.")

# ==========================================
# Configuration & Mappings
# ==========================================
MOD_TRANSLATION = {
    "(ph)": "[Phospho]",
    "(ox)": "[Oxidation]"
}

# Updated based on user debugging
INTENSITY_COL = "RelativeIntensity"
DEFAULT_THRESHOLD = 0.8

def translate_sequence(mgf_seq: str) -> str:
    """
    Translates an MGF peptide sequence to the AlphaPeptDeep TSV format.
    Example: 'KFS(ph)M(ox)K' -> '_KFS[Phospho]M[Oxidation]K_'
    """
    translated_seq = mgf_seq
    for mgf_mod, alpha_mod in MOD_TRANSLATION.items():
        translated_seq = translated_seq.replace(mgf_mod, alpha_mod)
    return f"_{translated_seq}_"

def parse_charge(charge_param: Any) -> int:
    """
    Safely extracts the integer charge from pyteomics MGF params.
    """
    if isinstance(charge_param, (list, tuple)):
        charge_param = charge_param[0]
    if isinstance(charge_param, str):
        charge_param = ''.join(filter(str.isdigit, charge_param))
    return int(charge_param)

def load_theoretical_library(tsv_path: str) -> Dict[Tuple[str, int], np.ndarray]:
    """
    Loads the AlphaPeptDeep TSV file and groups fragment ions by precursor.
    """
    print(f"Loading theoretical library from {tsv_path}...")
    df = pd.read_csv(tsv_path, sep='\t')
    
    if INTENSITY_COL not in df.columns:
        raise ValueError(f"Missing required intensity column '{INTENSITY_COL}' in TSV file.")

    theoretical_db = {}
    grouped = df.groupby(['ModifiedPeptide', 'PrecursorCharge'])
    
    for (peptide, charge), group in grouped:
        mz_array = group['FragmentMz'].values
        int_array = group[INTENSITY_COL].values
        theoretical_db[(peptide, charge)] = np.column_stack((mz_array, int_array))
        
    print(f"Loaded {len(theoretical_db)} unique theoretical precursors.")
    return theoretical_db

def filter_spectra_generator(
    mgf_path: str, 
    theoretical_db: Dict[Tuple[str, int], np.ndarray], 
    tol: float, 
    threshold: float
) -> Iterator[dict]:
    """
    A memory-efficient generator that yields only spectra with a similarity score > threshold.
    """
    print(f"Scanning MGF and calculating similarities (Threshold: > {threshold})...")
    
    processed_count = 0
    passed_count = 0

    with mgf.read(mgf_path) as reader:
        for spectrum in reader:
            processed_count += 1
            params = spectrum.get('params', {})
            
            raw_seq = params.get('seq')
            raw_charge = params.get('charge')
            
            # Skip spectra without required labels
            if not raw_seq or not raw_charge:
                continue
                
            charge = parse_charge(raw_charge)
            target_seq = translate_sequence(raw_seq)
            
            # Check if precursor exists in the theoretical library
            if (target_seq, charge) in theoretical_db:
                theo_spec = theoretical_db[(target_seq, charge)]
                
                exp_mz = spectrum['m/z array']
                exp_int = spectrum['intensity array']
                
                # Normalize experimental intensity to max=1.0
                if exp_int.size > 0 and exp_int.max() > 0:
                    exp_int_norm = exp_int / exp_int.max()
                else:
                    exp_int_norm = exp_int
                    
                exp_spec = np.column_stack((exp_mz, exp_int_norm))
                
                # Calculate similarity
                sim_score = gsp(spectrum_x=exp_spec, spectrum_y=theo_spec, tol=tol)
                
                # Yield spectrum if it passes the threshold
                if sim_score > threshold:
                    passed_count += 1
                    # Optional: Add the calculated score into the MGF params for future reference
                    spectrum['params']['gsp_score'] = round(sim_score, 4)
                    yield spectrum

    print(f"Filtering complete. Kept {passed_count} out of {processed_count} total spectra.")

def main():
    parser = argparse.ArgumentParser(
        description="Filter MGF spectra based on similarity to an AlphaPeptDeep theoretical library."
    )
    parser.add_argument("-m", "--mgf", required=True, help="Path to the input experimental MGF file.")
    parser.add_argument("-t", "--tsv", required=True, help="Path to the theoretical TSV file.")
    parser.add_argument("-o", "--output", default="filtered_high_quality.mgf", help="Path for the output MGF file.")
    parser.add_argument("--tol", type=float, default=0.02, help="Fragment m/z tolerance (default: 0.02).")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Minimum similarity score to keep (default: 0.8).")
    
    args = parser.parse_args()

    # 1. Load theoretical library
    theo_db = load_theoretical_library(args.tsv)
    
    # 2. Create the filtered spectra generator
    filtered_spectra = filter_spectra_generator(args.mgf, theo_db, args.tol, args.threshold)
    
    # 3. Write the passing spectra directly to a new MGF file
    print(f"Writing high-quality spectra to {args.output}...")
    mgf.write(filtered_spectra, args.output)
    print(f"Done! Filtered MGF saved successfully.")

if __name__ == "__main__":
    main()
