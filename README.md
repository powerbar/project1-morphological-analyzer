# Advanced Chinese Morphological Analyzer

A computational linguistics tool for deep morphological and syntactic analysis of Chinese text, with support for regional variants and linguistic feature extraction.

## 🎯 Features

- **Chinese Variant Detection**: Automatically detects Simplified, Traditional, or mixed Chinese text
- **Regional Variant Identification**: Recognizes Mainland, Taiwan, Hong Kong, and Singapore language patterns
- **Morphological Analysis**: Decomposes compound words into morphemes and classifies composition types
- **Measure Word Analysis**: Validates measure word (量词) compatibility with nouns and provides linguistic explanations
- **Aspect Marker Analysis**: Analyzes temporal aspect markers (了/着/过) with contextual meanings
- **Linguistic Feature Extraction**: Extracts complexity scores, POS distributions, and structural patterns

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- pip

### Installation
```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/chinese-morphological-analyzer.git
cd chinese-morphological-analyzer

# Install dependencies
pip install -r requirements.txt
```

### Usage
```bash
# Run test cases
python morphological_analyzer.py
```

**Custom analysis:**
```python
from morphological_analyzer import ChineseMorphologicalAnalyzer

# Create analyzer
analyzer = ChineseMorphologicalAnalyzer()

# Analyze a sentence
result = analyzer.analyze("我昨天买了三本书", detailed=True)

# Print formatted output
print(analyzer.format_output(result))
```

## 📊 Example Output

**Input:** `我昨天买了三本书`

**Output:**
```
Original Text: 我昨天买了三本书
Variant: SIMPLIFIED
Region: UNKNOWN

SEGMENTATION:
我 [r] 昨天 [t] 买 [v] 了 [ul] 三 [m] 本 [q] 书 [n]

COMPOUND WORD ANALYSIS:
昨天: 昨 + 天 (temporal expression)

MEASURE WORD ANALYSIS:
✓ Correct usage: '本' is compatible with '书' (bound_printed_materials)

ASPECT MARKER ANALYSIS:
Aspect marker '了' indicates perfective aspect: completed action
✓ Compatible with verb '买'
```

## 🧠 Linguistic Depth

This tool demonstrates understanding of:

- **Morphology**: Chinese word formation patterns (coordinate, modifier-head, verb-object, etc.)
- **Syntax**: Part-of-speech tagging and dependency structures
- **Semantics**: Measure word classifier semantics and compatibility
- **Aspect System**: Chinese temporal aspect markers and their meanings
- **Sociolinguistics**: Regional language variation across Chinese-speaking regions
- **Computational Methods**: NLP techniques for linguistic analysis

## 🛠️ Technical Stack

- **jieba**: Chinese text segmentation with POS tagging
- **OpenCC**: Traditional/Simplified Chinese conversion
- **Python 3.10+**: Core implementation

## 📁 Project Structure
```
chinese-morphological-analyzer/
├── morphological_analyzer.py    # Main analyzer implementation
├── requirements.txt             # Python dependencies
├── README.md                    # This file
└── test_results_*.txt          # Generated analysis results
```

## 🎓 Use Cases

- **Language Learning**: Understanding Chinese word structure and grammar
- **Translation Quality Assessment**: Analyzing linguistic features in translated text
- **Corpus Linguistics**: Extracting morphological patterns from large text corpora
- **NLP Research**: Preprocessing for Chinese NLP tasks
- **Localization**: Adapting content for different Chinese-speaking regions

## 📝 Sample Test Cases

The analyzer includes 8 test cases covering:
1. Aspect markers with measure words
2. Traditional Chinese variant
3. Durative aspect (在...着)
4. Experiential aspect (过)
5. Compound word morphology
6. Regional variants (Taiwan)
7. Measure word + beverage nouns
8. Verb-object compounds

## 🔬 Future Enhancements

- [ ] Web interface (Gradio/Streamlit)
- [ ] REST API for integration
- [ ] Expanded morpheme dictionary (1000+ entries)
- [ ] Dependency parsing visualization
- [ ] Batch processing for corpus analysis
- [ ] Export to linguistic annotation formats (CoNLL-U)

## 👤 Author

Hsiu-hsien Chen - Computational Linguist specializing in Chinese NLP

- Portfolio: 
- LinkedIn: https://www.linkedin.com/in/hsiuhsianchen/
- Email: hhchen00@yahoo.com

## 📄 License

MIT License - feel free to use this for learning and research purposes.

## 🙏 Acknowledgments

Built as part of a computational linguistics portfolio demonstrating deep understanding of Chinese morphology, syntax, and language variation.

---

**Note**: This project emphasizes linguistic depth over pure ML performance, showcasing understanding of language structure rather than just classification accuracy.