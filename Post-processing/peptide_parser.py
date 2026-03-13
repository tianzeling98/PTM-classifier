"""Construct the input dataframe for AlphaPeptDeep's Input"""

import re
import argparse
import pandas as pd
from typing import List, Dict

# Map raw modification tags to standard names
MOD_MAPPING = {
    "(ph)": "Phospho",
    "(ox)": "Oxidation"
}

def parse_peptide_string(raw_sequence: str, charge: int) -> Dict[str, str]:
    """
    Parses a modified peptide string into a structured dictionary.
    """
    bare_sequence = []
    mods = []
    mod_sites = []
    
    # Regex to match one amino acid and an optional modification tag
    pattern = re.compile(r'([A-Z])(\([a-z]+\))?')
    
    site_index = 0
    for match in pattern.finditer(raw_sequence):
        site_index += 1
        amino_acid = match.group(1)
        mod_tag = match.group(2)
        
        bare_sequence.append(amino_acid)
        
        if mod_tag:
            if mod_tag in MOD_MAPPING:
                mod_name = MOD_MAPPING[mod_tag]
                # Format: ModificationName@AminoAcid (e.g., Phospho@S)
                formatted_mod = f"{mod_name}@{amino_acid}"
                
                mods.append(formatted_mod)
                mod_sites.append(str(site_index))
            else:
                raise ValueError(f"Unknown modification tag '{mod_tag}' in '{raw_sequence}'")

    return {
        "sequence": "".join(bare_sequence),
        "mods": ";".join(mods),
        "mod_sites": ";".join(mod_sites),
        "charge": charge
    }

def process_peptide_lines(input_lines: List[str]) -> pd.DataFrame:
    """
    Processes a list of raw peptide lines and converts them into a DataFrame.
    """
    parsed_data = []
    
    for line_num, line in enumerate(input_lines, 1):
        line = line.strip()
        if not line:
            continue
            
        try:
            # Remove single/double quotes and split by comma
            clean_line = line.replace("'", "").replace('"', "")
            
            # Ensure the line has exactly one comma separating sequence and charge
            if ',' not in clean_line:
                print(f"Warning: Skipping line {line_num}, missing comma separator: '{line}'")
                continue
                
            raw_seq, charge_str = clean_line.split(',', 1)
            
            raw_seq = raw_seq.strip()
            charge = int(charge_str.strip())
            
            parsed_record = parse_peptide_string(raw_seq, charge)
            parsed_data.append(parsed_record)
            
        except ValueError as e:
            print(f"Warning: Skipping line {line_num} due to parsing error: {e}")
        except Exception as e:
            print(f"Warning: Malformed data on line {line_num}: '{line}'. Error: {e}")

    return pd.DataFrame(parsed_data)

def main():
    """
    Main CLI entry point.
    """
    # Set up command-line argument parsing
    parser = argparse.ArgumentParser(
        description="Parse peptide sequences with modifications from a TXT file into a structured CSV."
    )
    parser.add_argument(
        "input_file", 
        help="Path to the input TXT file (format per line: 'Sequence, Charge')"
    )
    parser.add_argument(
        "-o", "--output", 
        default="parsed_peptides.csv", 
        help="Path to the output CSV file (default: parsed_peptides.csv)"
    )
    
    args = parser.parse_args()

    # 1. Read the input file
    try:
        with open(args.input_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"Error: The file '{args.input_file}' was not found.")
        return
    except Exception as e:
        print(f"Error reading file: {e}")
        return

    print(f"Reading {len(lines)} lines from '{args.input_file}'...")

    # 2. Process the data
    df = process_peptide_lines(lines)

    if df.empty:
        print("No valid data was parsed. Please check your input file format.")
        return

    # 3. Save to CSV
    df.to_csv(args.output, index=False)
    print(f"Successfully saved parsed data to '{args.output}'\n")
    
    # 4. Show a quick preview in the console
    print("Data Preview (Top 5 rows):")
    print(df.head().to_markdown(index=True))

if __name__ == "__main__":
    main()
