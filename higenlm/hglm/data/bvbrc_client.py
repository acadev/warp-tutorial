"""
Simple BV-BRC API Client
"""

import requests
import logging
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

class SimpleBVBRCClient:
    """Simple client for BV-BRC API"""
    
    def __init__(self, base_url: str = "https://www.bv-brc.org/api"):
        self.base_url = base_url
        self.session = requests.Session()
        self.session.headers.update({
            'Accept': 'application/json'
        })
    
    def get_genomes(self, limit: int = 10, offset: int = 0) -> List[Dict]:
        """Get genome metadata from BV-BRC"""
        
        url = f"{self.base_url}/genome/"
        
        try:
            # First, try simple pagination
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            # Data is returned as a direct list
            if isinstance(data, list):
                genomes = data[offset:offset + limit]
            else:
                logger.error(f"Unexpected data format: {type(data)}")
                return []
            
            # Filter for bacterial genomes with decent quality 
            filtered_genomes = []
            for genome in genomes:
                # Accept bacterial genomes with complete or WGS status and good quality
                if (genome.get('superkingdom') == 'Bacteria' and 
                    genome.get('genome_status') in ['Complete', 'WGS'] and
                    genome.get('genome_quality') in ['Good', 'Poor']):
                    filtered_genomes.append(genome)
                
                # Stop when we have enough
                if len(filtered_genomes) >= limit:
                    break
            
            logger.info(f"Retrieved {len(filtered_genomes)} bacterial genomes from BV-BRC")
            return filtered_genomes
            
        except requests.RequestException as e:
            logger.error(f"Error querying BV-BRC API: {e}")
            return []
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            return []
