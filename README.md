# Second Assessment - Audio Classification: Cats vs Dogs

## Team Members
- Mauricio Aguilar Pacheco - A01663667
- Nicole Kapellmann Lepine - A01664563
- Gerardo Pontones Sariñana - A01664332
- Yamilet Lozada Rangel - A01664113
- Darío Mariscal Rocha - A01658815
- Luis Enrique Morales Pérez - A01657287
- Max Asiel Martínez De la Huerta - A01657287

**Professor:** Emmanuel Paez  
**Subject:** Artificial Intelligence to the Data Science

## Project Overview

This project implements an audio classification system to distinguish between cat and dog vocalizations using machine learning techniques. The assessment demonstrates comprehensive audio signal processing, feature extraction, and pattern recognition capabilities.

## Dataset

The project uses the **Audio Cats and Dogs** dataset from Kaggle, which contains:
- **277 total audio files** (.wav format)
- **164 cat vocalizations** (115 train, 49 test)
- **113 dog vocalizations** (64 train, 49 test)
- All recordings at **16 kHz sample rate**
- Duration ranges: Cats (6-12 seconds), Dogs (2-7 seconds)

## Project Structure

### 2.1 Data Set Visualization
Comprehensive analysis of audio characteristics including:
- **Waveform Analysis**: Amplitude patterns and duration differences
- **Amplitude Envelope**: Energy distribution over time using ADSR model
- **Zero Crossing Rate (ZCR)**: Frequency content indicators
- **Spectrograms**: Time-frequency representations
- **FFT Analysis**: Dominant frequency identification
- **RMS Energy**: Signal power analysis

### 2.2 Feature Extraction
Extraction of 68 audio features per file:
- **Temporal Features**: RMS (mean, std, max, min), Zero Crossing Rate
- **Spectral Features**: Centroid, Bandwidth, Rolloff (85%, 95%), Flatness
- **Cepstral Features**: 13 MFCCs with statistics
- **Chroma Features**: 12 pitch classes
- **Spectral Contrast**: 7 frequency bands
- **Tempo Estimation**: Beat tracking

## Key Findings

### Distinguishing Characteristics

#### Cat Vocalizations:
- **Higher frequency content**: Spectral centroid ~1720 Hz
- **Wider frequency range**: Bandwidth ~1593 Hz
- **Lower energy levels**: RMS mean ~0.080
- **Longer, sustained sounds**: 8-12 seconds average
- **Higher ZCR**: 0.0995 (indicating higher pitch)

#### Dog Vocalizations:
- **Lower frequency content**: Spectral centroid ~1130 Hz
- **Higher energy/amplitude**: RMS mean ~0.105
- **Shorter, explosive bursts**: 3-7 seconds average
- **More concentrated spectral energy**: Bandwidth ~1074 Hz
- **Lower ZCR**: 0.0681 (indicating lower pitch)

### Statistical Analysis

All major features showed **statistically significant differences** (p < 0.05) between classes:
- **Spectral Centroid**: t-statistic = 10.48, p < 0.001
- **Bandwidth**: t-statistic = 12.42, p < 0.001
- **Rolloff**: t-statistic = 12.53, p < 0.001
- **RMS Energy**: t-statistic = -3.54, p < 0.001

### Feature Importance

Random Forest analysis revealed top discriminative features:
1. Spectral features (centroid, bandwidth, rolloff)
2. Temporal features (RMS, ZCR)
3. Lower-order MFCCs (1-5)
4. Spectral flatness

## Technical Implementation

### Dependencies
- Python 3.8+
- NumPy, Pandas, Matplotlib
- Librosa (audio processing)
- Scikit-learn (machine learning)
- Seaborn (visualization)

### Installation
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Usage
```bash
# Run Jupyter notebook
jupyter notebook second_assessment_clean.ipynb
```

## Conclusions

The analysis successfully identified clear acoustic differences between cat and dog vocalizations across multiple dimensions:

1. **Frequency Domain**: Cats produce higher-pitched sounds with broader frequency content, while dogs generate lower-pitched, more focused vocalizations.

2. **Temporal Domain**: Dogs exhibit higher energy levels with shorter, more explosive patterns, while cats show sustained, moderate-energy vocalizations.

3. **Feature Separability**: PCA visualization shows reasonable class separation with some overlap, suggesting non-linear classification methods would be optimal.

4. **Model Readiness**: The extracted 68-dimensional feature vector provides a robust foundation for machine learning classification with expected high accuracy based on feature discriminability.

The comprehensive feature set combines temporal, spectral, and cepstral characteristics, providing multiple complementary perspectives on the audio signals. This multi-faceted approach ensures robust classification capability even in the presence of noise or recording variations.

## Future Work

Potential improvements include:
- Deep learning approaches (CNN on spectrograms)
- Real-time classification implementation
- Extended dataset with more animal classes
- Noise robustness testing
- Mobile application development

## Acknowledgments

Special thanks to Professor Emmanuel Paez for guidance throughout this project and the Kaggle community for providing the dataset.