#!/usr/bin/env python3

"""
Simple test to verify BV-BRC API connectivity and query format.
"""

import requests
import json

def test_bvbrc_api():
    """Test BV-BRC API with a simple query."""
    
    # Let's try different API endpoints
    base_urls = [
        "https://www.bv-brc.org/api",
        "https://www.patricbrc.org/api"
    ]
    
    for base_url in base_urls:
        print(f"\nTesting {base_url}...")
        
        # Test simple GET request first
        try:
            response = requests.get(f"{base_url}/genome/", timeout=10)
            print(f"Status Code: {response.status_code}")
            
            if response.status_code == 200:
                try:
                    data = response.json()
                    print(f"Found {len(data)} genomes")
                    if data and len(data) > 0:
                        print("Sample genome:")
                        print(json.dumps(data[0], indent=2))
                        return  # Success!
                except:
                    print("Response is not JSON")
                    print(f"Response text: {response.text[:200]}...")
            else:
                print(f"Error: {response.text[:200]}...")
                
        except Exception as e:
            print(f"Connection error: {e}")
    
    # If BV-BRC doesn't work, let's suggest alternative approach
    print("\n=== BV-BRC API seems to have changed or is not accessible ===")
    print("Alternative approach: Use NCBI datasets or other sources")
    print("For now, let's create a mock dataset for testing the integrated model")

if __name__ == "__main__":
    test_bvbrc_api()
