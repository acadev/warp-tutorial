#!/usr/bin/env python3
"""Debug BV-BRC API responses"""

import requests
import json

def test_bvbrc_api():
    """Test BV-BRC API endpoint"""
    
    base_url = "https://www.bv-brc.org/api"
    url = f"{base_url}/genome/"
    
    try:
        print(f"Testing URL: {url}")
        response = requests.get(url, timeout=30)
        print(f"Status code: {response.status_code}")
        print(f"Headers: {dict(response.headers)}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"Data type: {type(data)}")
            
            if isinstance(data, list):
                print(f"Number of items: {len(data)}")
                if data:
                    print("First item:")
                    print(json.dumps(data[0], indent=2))
                    
                    # Check for bacterial genomes with complete status
                    complete_bacterial = []
                    for i, genome in enumerate(data[:100]):  # Check first 100
                        if (genome.get('superkingdom') == 'Bacteria' and 
                            genome.get('genome_status') == 'Complete'):
                            complete_bacterial.append(genome)
                        
                        if len(complete_bacterial) >= 5:
                            break
                    
                    print(f"\nFound {len(complete_bacterial)} complete bacterial genomes in first 100 entries")
                    if complete_bacterial:
                        print("Example complete bacterial genome:")
                        print(json.dumps(complete_bacterial[0], indent=2))
            else:
                print(f"Data: {data}")
        else:
            print(f"Error: {response.text}")
            
    except Exception as e:
        print(f"Exception: {e}")

if __name__ == "__main__":
    test_bvbrc_api()
