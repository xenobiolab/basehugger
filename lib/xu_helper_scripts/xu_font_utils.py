"""
xu_font_utils.py

Configures editable Arial fonts (Type 42 PDF/SVG embedding) for matplotlib plots.

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/26
"""

import os
import urllib.request
import matplotlib
import matplotlib.font_manager as fm

def setup_editable_fonts():
    """
    Sets up Arial and Arial Bold fonts to ensure editable vector text in Adobe Illustrator,
    even when running on headless Linux systems (like Ubuntu) that don't have Arial pre-installed.
    
    Downloads the fonts if missing, registers them in matplotlib, and applies the necessary
    rcParams for Type 42 PDF/SVG embedding.
    """
    # 1. Define paths
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    font_dir = os.path.join(base_dir, "fonts")
    os.makedirs(font_dir, exist_ok=True)
    
    fonts_to_download = {
        "Arial.ttf": "https://raw.githubusercontent.com/root-project/root/master/fonts/arial.ttf",
        "Arial_Bold.ttf": "https://raw.githubusercontent.com/root-project/root/master/fonts/arialbd.ttf"
    }
    
    # 2. Download if missing
    for filename, url in fonts_to_download.items():
        dest_path = os.path.join(font_dir, filename)
        if not os.path.exists(dest_path):
            print(f"  [font setup] Downloading {filename}...")
            try:
                urllib.request.urlretrieve(url, dest_path)
            except Exception as e:
                print(f"  [font setup] WARNING: Failed to download {filename}: {e}")
                
    # 3. Register with Matplotlib's font manager
    for filename in fonts_to_download.keys():
        dest_path = os.path.join(font_dir, filename)
        if os.path.exists(dest_path):
            try:
                fm.fontManager.addfont(dest_path)
            except Exception as e:
                print(f"  [font setup] WARNING: Failed to register font {filename}: {e}")
                
    # 4. Set Matplotlib rcParams for editable text
    # Ensure fonts are embedded as TrueType font subsets rather than vector paths
    matplotlib.rcParams['pdf.fonttype'] = 42
    matplotlib.rcParams['ps.fonttype'] = 42
    # Prevent SVG text from being converted to outline paths
    matplotlib.rcParams['svg.fonttype'] = 'none'
    # Force the font family to Arial for editable text
    matplotlib.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
    matplotlib.rcParams['font.family'] = 'sans-serif'
    # Disable use14corefonts so custom TrueType fonts can be embedded
    matplotlib.rcParams['pdf.use14corefonts'] = False
