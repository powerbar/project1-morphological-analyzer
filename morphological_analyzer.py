# Advanced Chinese Morphological Analyzer
# Complete implementation with all core components
# Learning project for Hsiu-hsien Chen
# 202512250022

import jieba
import jieba.posseg as pseg
from opencc import OpenCC
import re
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import json

# ============================================================================
# Data Models
# ============================================================================

class ChineseVariant(Enum):
    SIMPLIFIED = "simplified"
    TRADITIONAL = "traditional"
    MIXED = "mixed"

class Region(Enum):
    MAINLAND = "mainland"
    TAIWAN = "taiwan"
    HONGKONG = "hongkong"
    SINGAPORE = "singapore"
    UNKNOWN = "unknown"

@dataclass
class SegmentationResult:
    """Result of word segmentation"""
    tokens: List[str]
    pos_tags: List[str]
    variant: ChineseVariant
    confidence: float

@dataclass
class MorphemeAnalysis:
    """Morphological analysis of a compound word"""
    word: str
    morphemes: List[str]
    composition_type: str  # coordinate, subordinate, verb-object, etc.
    meanings: List[str]

@dataclass
class MeasureWordAnalysis:
    """Analysis of measure word (量词)"""
    measure_word: str
    compatible_nouns: List[str]
    semantic_category: str
    example_usage: str

@dataclass
class AspectMarkerAnalysis:
    """Analysis of aspect markers (了/着/过)"""
    marker: str
    aspect_type: str  # perfective, durative, experiential
    temporal_meaning: str
    verb_compatibility: List[str]

# ============================================================================
# Core Morphological Analyzer
# ============================================================================

class ChineseMorphologicalAnalyzer:
    """
    Advanced Chinese morphological analyzer with linguistic depth
    """
    
    def __init__(self):
        # Initialize converters
        self.s2t = OpenCC('s2t')  # Simplified to Traditional
        self.t2s = OpenCC('t2s')  # Traditional to Simplified
        
        # Load custom dictionaries
        self._load_custom_dictionaries()
        
        # Initialize measure word database
        self.measure_words = self._init_measure_words()
        
        # Initialize aspect marker database
        self.aspect_markers = self._init_aspect_markers()
        
        # Regional lexicon markers
        self.regional_markers = self._init_regional_markers()
        
    def _load_custom_dictionaries(self):
        """Load custom dictionaries for better segmentation"""
        # Add domain-specific terms to jieba
        custom_words = [
            "人工智能", "机器学习", "自然语言处理",
            "深度学习", "神经网络", "计算语言学"
        ]
        for word in custom_words:
            jieba.add_word(word)
    
    def _init_measure_words(self) -> Dict[str, MeasureWordAnalysis]:
        """Initialize measure word database"""
        return {
            "本": MeasureWordAnalysis(
                measure_word="本",
                compatible_nouns=["书", "杂志", "词典", "笔记本"],
                semantic_category="bound_printed_materials",
                example_usage="一本书 (one book)"
            ),
            "件": MeasureWordAnalysis(
                measure_word="件",
                compatible_nouns=["衣服", "事情", "行李", "家具"],
                semantic_category="general_items_or_matters",
                example_usage="一件衣服 (one piece of clothing)"
            ),
            "条": MeasureWordAnalysis(
                measure_word="条",
                compatible_nouns=["河", "路", "鱼", "裤子", "消息"],
                semantic_category="long_narrow_objects",
                example_usage="一条河 (one river)"
            ),
            "张": MeasureWordAnalysis(
                measure_word="张",
                compatible_nouns=["纸", "桌子", "床", "照片", "嘴"],
                semantic_category="flat_objects_or_faces",
                example_usage="一张纸 (one sheet of paper)"
            ),
            "个": MeasureWordAnalysis(
                measure_word="个",
                compatible_nouns=["人", "苹果", "问题", "方法"],
                semantic_category="general_classifier",
                example_usage="一个人 (one person)"
            ),
            "只": MeasureWordAnalysis(
                measure_word="只",
                compatible_nouns=["猫", "狗", "鸟", "手", "眼睛"],
                semantic_category="animals_or_paired_body_parts",
                example_usage="一只猫 (one cat)"
            ),
            "瓶": MeasureWordAnalysis(
                measure_word="瓶",
                compatible_nouns=["水", "酒", "可乐", "牛奶"],
                semantic_category="bottled_liquids",
                example_usage="一瓶水 (one bottle of water)"
            ),
            "杯": MeasureWordAnalysis(
                measure_word="杯",
                compatible_nouns=["咖啡", "茶", "水", "酒"],
                semantic_category="beverages_in_cups",
                example_usage="一杯咖啡 (one cup of coffee)"
            ),
        }
    
    def _init_aspect_markers(self) -> Dict[str, AspectMarkerAnalysis]:
        """Initialize aspect marker database"""
        return {
            "了": AspectMarkerAnalysis(
                marker="了",
                aspect_type="perfective",
                temporal_meaning="completed action or change of state",
                verb_compatibility=["买", "吃", "去", "来", "看", "做"]
            ),
            "着": AspectMarkerAnalysis(
                marker="着",
                aspect_type="durative",
                temporal_meaning="ongoing action or state",
                verb_compatibility=["站", "坐", "躺", "开", "穿", "戴"]
            ),
            "过": AspectMarkerAnalysis(
                marker="过",
                aspect_type="experiential",
                temporal_meaning="past experience",
                verb_compatibility=["去", "吃", "看", "学", "住", "做"]
            ),
        }
    
    def _init_regional_markers(self) -> Dict[Region, Dict[str, str]]:
        """Initialize regional vocabulary markers"""
        return {
            Region.MAINLAND: {
                "手机": "mobile phone",
                "网络": "internet",
                "软件": "software",
                "信息": "information",
                "出租车": "taxi",
                "垃圾": "garbage"
            },
            Region.TAIWAN: {
                "手機": "mobile phone",
                "網路": "internet",
                "軟體": "software",
                "資訊": "information",
                "計程車": "taxi",
                "垃圾": "garbage"
            },
            Region.SINGAPORE: {
                "组屋": "public housing",
                "巴刹": "wet market",
                "咖啡店": "coffee shop"
            },
            Region.HONGKONG: {
                "屋企": "home",
                "返工": "go to work",
                "靚仔": "handsome guy",
                "搞掂": "done/settled"
            }
        }
    
    # ========================================================================
    # Main Analysis Methods
    # ========================================================================
    
    def analyze(self, text: str, detailed: bool = True) -> Dict:
        """
        Comprehensive morphological analysis
        
        Args:
            text: Input Chinese text
            detailed: Whether to include detailed linguistic analysis
        
        Returns:
            Dictionary with complete analysis
        """
        # Detect variant and region
        variant = self.detect_variant(text)
        region = self.detect_region(text)
        
        # Normalize to simplified for processing
        normalized_text = self.normalize_text(text, target_variant=ChineseVariant.SIMPLIFIED)
        
        # Segment text
        segmentation = self.segment(normalized_text)
        
        # Analyze compounds
        compounds = self.analyze_compounds(segmentation.tokens)
        
        # Detect measure words
        measure_word_usage = self.analyze_measure_words(segmentation.tokens)
        
        # Detect aspect markers
        aspect_usage = self.analyze_aspect_markers(normalized_text, segmentation.tokens)
        
        result = {
            "original_text": text,
            "normalized_text": normalized_text,
            "variant": variant.value,
            "region": region.value,
            "segmentation": {
                "tokens": segmentation.tokens,
                "pos_tags": segmentation.pos_tags,
                "confidence": segmentation.confidence
            }
        }
        
        if detailed:
            result.update({
                "compound_analysis": compounds,
                "measure_words": measure_word_usage,
                "aspect_markers": aspect_usage,
                "linguistic_features": self.extract_linguistic_features(
                    segmentation.tokens, segmentation.pos_tags
                )
            })
        
        return result
    
    def detect_variant(self, text: str) -> ChineseVariant:
        """Detect if text is simplified, traditional, or mixed"""
        # Simplified-only characters
        simplified_chars = set('个国会门开关习态')
        # Traditional-only characters
        traditional_chars = set('個國會門開關習態')
        
        has_simplified = any(char in text for char in simplified_chars)
        has_traditional = any(char in text for char in traditional_chars)
        
        if has_simplified and has_traditional:
            return ChineseVariant.MIXED
        elif has_traditional:
            return ChineseVariant.TRADITIONAL
        else:
            return ChineseVariant.SIMPLIFIED
    
    def detect_region(self, text: str) -> Region:
        """Detect regional variant based on vocabulary markers"""
        scores = {region: 0 for region in Region}
        
        for region, markers in self.regional_markers.items():
            for marker in markers.keys():
                if marker in text:
                    scores[region] += 1
        
        # Get region with highest score
        max_score = max(scores.values())
        if max_score == 0:
            return Region.UNKNOWN
        
        for region, score in scores.items():
            if score == max_score:
                return region
        
        return Region.UNKNOWN
    
    def normalize_text(self, text: str, target_variant: ChineseVariant) -> str:
        """Convert text to target variant"""
        if target_variant == ChineseVariant.TRADITIONAL:
            return self.s2t.convert(text)
        else:
            return self.t2s.convert(text)
    
    def segment(self, text: str) -> SegmentationResult:
        """
        Segment Chinese text into words with POS tags
        Uses enhanced segmentation to properly split measure words and aspect markers
        """
        # Use jieba with POS tagging
        words_pos = list(pseg.cut(text))
        
        tokens = [word for word, pos in words_pos]
        pos_tags = [pos for word, pos in words_pos]
        
        # Post-process to improve segmentation for linguistic analysis
        tokens, pos_tags = self._improve_segmentation(tokens, pos_tags)
        
        # Calculate confidence (simplified heuristic)
        confidence = 0.9  # Base confidence
        
        return SegmentationResult(
            tokens=tokens,
            pos_tags=pos_tags,
            variant=self.detect_variant(text),
            confidence=confidence
        )
    
    def _improve_segmentation(self, tokens: List[str], pos_tags: List[str]) -> Tuple[List[str], List[str]]:
        """
        Post-process segmentation to split measure words and aspect markers
        This helps with better linguistic analysis
        """
        new_tokens = []
        new_pos_tags = []
        
        for i, (token, pos) in enumerate(zip(tokens, pos_tags)):
            # Case 1: Split measure word + noun (e.g., 本书 → 本 + 书)
            if len(token) == 2 and token[0] in self.measure_words:
                new_tokens.append(token[0])
                new_tokens.append(token[1])
                new_pos_tags.append('q')  # measure word POS
                new_pos_tags.append('n')  # noun POS
                
            # Case 2: Split verb + aspect marker (e.g., 去过 → 去 + 过)
            elif len(token) == 2 and token[1] in self.aspect_markers:
                new_tokens.append(token[0])
                new_tokens.append(token[1])
                new_pos_tags.append('v')  # verb POS
                new_pos_tags.append('u')  # auxiliary/particle POS
                
            # Case 3: Split number + measure word (e.g., 三本 → 三 + 本)
            elif len(token) == 2 and token[1] in self.measure_words and token[0].isdigit():
                new_tokens.append(token[0])
                new_tokens.append(token[1])
                new_pos_tags.append('m')  # number POS
                new_pos_tags.append('q')  # measure word POS
                
            # Case 4: Keep token as is
            else:
                new_tokens.append(token)
                new_pos_tags.append(pos)
        
        return new_tokens, new_pos_tags
    
    def analyze_compounds(self, tokens: List[str]) -> List[MorphemeAnalysis]:
        """
        Analyze compound words into morphemes
        """
        compounds = []
        
        for token in tokens:
            if len(token) >= 2:  # Only analyze multi-character words
                analysis = self.decompose_compound(token)
                if analysis:
                    compounds.append(analysis)
        
        return compounds
    
    def decompose_compound(self, word: str) -> Optional[MorphemeAnalysis]:
        """
        Decompose compound word into morphemes and classify composition type
        """
        if len(word) < 2:
            return None
        
        # Common two-character compounds
        if len(word) == 2:
            char1, char2 = word[0], word[1]
            
            # Determine composition type (simplified heuristic)
            composition_type = self._classify_composition(word, char1, char2)
            
            return MorphemeAnalysis(
                word=word,
                morphemes=[char1, char2],
                composition_type=composition_type,
                meanings=self._get_morpheme_meanings(char1, char2)
            )
        
        # Three-character compounds
        elif len(word) == 3:
            return MorphemeAnalysis(
                word=word,
                morphemes=[word[0], word[1], word[2]],
                composition_type="complex",
                meanings=[]
            )
        
        return None
    
    def _classify_composition(self, word: str, char1: str, char2: str) -> str:
        """Classify compound composition type"""
        # Coordinate compounds (并列): 朋友 (friend-friend)
        coordinate = ["朋友", "道路", "国家", "语言", "开关"]
        if word in coordinate:
            return "coordinate"
        
        # Modifier-head (偏正): 火车 (fire-vehicle = train)
        modifier_head = ["火车", "电脑", "白菜", "红茶", "黑板"]
        if word in modifier_head:
            return "modifier-head"
        
        # Verb-object (动宾): 吃饭 (eat-rice)
        verb_object = ["吃饭", "看书", "开车", "学习", "工作"]
        if word in verb_object:
            return "verb-object"
        
        # Verb-complement (动补): 看见 (see-perceive)
        verb_complement = ["看见", "听到", "提高", "扩大"]
        if word in verb_complement:
            return "verb-complement"
        
        # Subject-predicate (主谓): 地震 (earth-shake)
        subject_predicate = ["地震", "日出", "年轻"]
        if word in subject_predicate:
            return "subject-predicate"
        
        return "unknown"
    
    def _get_morpheme_meanings(self, char1: str, char2: str) -> List[str]:
        """Get meanings of individual morphemes"""
        # Simplified morpheme dictionary
        morpheme_dict = {
            "火": "fire",
            "车": "vehicle",
            "电": "electricity",
            "脑": "brain",
            "手": "hand",
            "机": "machine",
            "朋": "friend",
            "友": "friend"
        }
        
        meanings = []
        if char1 in morpheme_dict:
            meanings.append(f"{char1}: {morpheme_dict[char1]}")
        if char2 in morpheme_dict:
            meanings.append(f"{char2}: {morpheme_dict[char2]}")
        
        return meanings
    
    def analyze_measure_words(self, tokens: List[str]) -> List[Dict]:
        """
        Detect and analyze measure word usage
        """
        results = []
        
        for i, token in enumerate(tokens):
            if token in self.measure_words:
                analysis = self.measure_words[token]
                
                # Check if preceded by numeral
                preceding_context = tokens[i-1] if i > 0 else None
                following_context = tokens[i+1] if i < len(tokens)-1 else None
                
                # Check noun compatibility
                is_compatible = (
                    following_context in analysis.compatible_nouns
                    if following_context else None
                )
                
                results.append({
                    "measure_word": token,
                    "position": i,
                    "preceding": preceding_context,
                    "following": following_context,
                    "semantic_category": analysis.semantic_category,
                    "is_compatible": is_compatible,
                    "explanation": self._explain_measure_word(analysis, following_context)
                })
        
        return results
    
    def _explain_measure_word(
        self,
        analysis: MeasureWordAnalysis,
        noun: Optional[str]
    ) -> str:
        """Generate linguistic explanation for measure word usage"""
        if noun and noun in analysis.compatible_nouns:
            return f"✓ Correct usage: '{analysis.measure_word}' is compatible with '{noun}' ({analysis.semantic_category})"
        elif noun and noun not in analysis.compatible_nouns:
            return f"⚠ Potential error: '{analysis.measure_word}' may not be the best classifier for '{noun}'. Compatible nouns: {', '.join(analysis.compatible_nouns[:3])}"
        else:
            return f"Measure word '{analysis.measure_word}' is used for {analysis.semantic_category}"
    
    def analyze_aspect_markers(self, text: str, tokens: List[str]) -> List[Dict]:
        """
        Detect and analyze aspect marker usage (了/着/过)
        """
        results = []
        
        for i, token in enumerate(tokens):
            if token in self.aspect_markers:
                analysis = self.aspect_markers[token]
                
                # Find the verb this marker attaches to
                verb = tokens[i-1] if i > 0 else None
                
                results.append({
                    "aspect_marker": token,
                    "position": i,
                    "attached_verb": verb,
                    "aspect_type": analysis.aspect_type,
                    "temporal_meaning": analysis.temporal_meaning,
                    "explanation": self._explain_aspect(analysis, verb)
                })
        
        return results
    
    def _explain_aspect(
        self,
        analysis: AspectMarkerAnalysis,
        verb: Optional[str]
    ) -> str:
        """Generate linguistic explanation for aspect marker"""
        explanation = f"Aspect marker '{analysis.marker}' indicates {analysis.aspect_type} aspect: {analysis.temporal_meaning}"
        
        if verb:
            if verb in analysis.verb_compatibility:
                explanation += f". ✓ Compatible with verb '{verb}'"
            else:
                explanation += f". Note: '{verb}' may have restricted compatibility with this aspect"
        
        return explanation
    
    def extract_linguistic_features(
        self,
        tokens: List[str],
        pos_tags: List[str]
    ) -> Dict:
        """
        Extract high-level linguistic features
        """
        return {
            "sentence_length": len(tokens),
            "average_word_length": sum(len(t) for t in tokens) / len(tokens) if tokens else 0,
            "pos_distribution": self._count_pos_tags(pos_tags),
            "has_aspect_markers": any(t in ["了", "着", "过"] for t in tokens),
            "has_measure_words": any(t in self.measure_words for t in tokens),
            "complexity_score": self._calculate_complexity(tokens, pos_tags)
        }
    
    def _count_pos_tags(self, pos_tags: List[str]) -> Dict[str, int]:
        """Count POS tag distribution"""
        counts = {}
        for tag in pos_tags:
            counts[tag] = counts.get(tag, 0) + 1
        return counts
    
    def _calculate_complexity(self, tokens: List[str], pos_tags: List[str]) -> float:
        """Calculate sentence complexity score (0-1)"""
        # Simple heuristic based on:
        # - Number of verbs
        # - Presence of aspect markers
        # - Average word length
        # - Clause count
        
        num_verbs = sum(1 for tag in pos_tags if tag.startswith('v'))
        has_aspect = any(t in ["了", "着", "过"] for t in tokens)
        avg_length = sum(len(t) for t in tokens) / len(tokens) if tokens else 0
        
        complexity = min(1.0, (num_verbs * 0.2 + (0.2 if has_aspect else 0) + avg_length * 0.1))
        return round(complexity, 2)
    
    def format_output(self, analysis: Dict, format_type: str = "detailed") -> str:
        """
        Format analysis output for display
        """
        if format_type == "simple":
            return self._format_simple(analysis)
        else:
            return self._format_detailed(analysis)
    
    def _format_simple(self, analysis: Dict) -> str:
        """Simple formatted output"""
        output = f"Text: {analysis['original_text']}\n"
        output += f"Variant: {analysis['variant']} | Region: {analysis['region']}\n"
        output += f"Tokens: {' / '.join(analysis['segmentation']['tokens'])}\n"
        return output
    
    def _format_detailed(self, analysis: Dict) -> str:
        """Detailed formatted output with linguistic explanations"""
        output = "=" * 60 + "\n"
        output += "CHINESE MORPHOLOGICAL ANALYSIS\n"
        output += "=" * 60 + "\n\n"
        
        output += f"Original Text: {analysis['original_text']}\n"
        output += f"Variant: {analysis['variant'].upper()}\n"
        output += f"Region: {analysis['region'].upper()}\n"
        output += f"Normalized: {analysis['normalized_text']}\n\n"
        
        output += "SEGMENTATION:\n"
        output += "-" * 60 + "\n"
        tokens = analysis['segmentation']['tokens']
        pos_tags = analysis['segmentation']['pos_tags']
        for token, pos in zip(tokens, pos_tags):
            output += f"  {token:10s} [{pos}]\n"
        output += "\n"
        
        if 'compound_analysis' in analysis and analysis['compound_analysis']:
            output += "COMPOUND WORD ANALYSIS:\n"
            output += "-" * 60 + "\n"
            for compound in analysis['compound_analysis']:
                output += f"  {compound.word}:\n"
                output += f"    Morphemes: {' + '.join(compound.morphemes)}\n"
                output += f"    Type: {compound.composition_type}\n"
                if compound.meanings:
                    output += f"    Meanings: {'; '.join(compound.meanings)}\n"
                output += "\n"
        
        if 'measure_words' in analysis and analysis['measure_words']:
            output += "MEASURE WORD ANALYSIS:\n"
            output += "-" * 60 + "\n"
            for mw in analysis['measure_words']:
                output += f"  {mw['explanation']}\n"
            output += "\n"
        
        if 'aspect_markers' in analysis and analysis['aspect_markers']:
            output += "ASPECT MARKER ANALYSIS:\n"
            output += "-" * 60 + "\n"
            for asp in analysis['aspect_markers']:
                output += f"  {asp['explanation']}\n"
            output += "\n"
        
        if 'linguistic_features' in analysis:
            output += "LINGUISTIC FEATURES:\n"
            output += "-" * 60 + "\n"
            features = analysis['linguistic_features']
            output += f"  Sentence length: {features['sentence_length']} tokens\n"
            output += f"  Average word length: {features['average_word_length']:.2f} characters\n"
            output += f"  Complexity score: {features['complexity_score']}\n"
            output += f"  Has aspect markers: {'Yes' if features['has_aspect_markers'] else 'No'}\n"
            output += f"  Has measure words: {'Yes' if features['has_measure_words'] else 'No'}\n"
        
        output += "\n" + "=" * 60 + "\n"
        return output


# ============================================================================
# Example Usage and Testing
# ============================================================================

def main():
    """Example usage of the morphological analyzer"""
    
    from datetime import datetime
    
    analyzer = ChineseMorphologicalAnalyzer()
    
    # Test cases covering various linguistic phenomena
    test_sentences = [
        "我昨天买了三本书。",  # Aspect marker + measure word
        "我買了三本書。",  # Traditional variant
        "他在看书。",  # Durative aspect
        "我去过北京。",  # Experiential aspect
        "火车很快。",  # Compound word
        "我要買手機。",  # Taiwan variant
        "一杯咖啡",  # Measure word with beverage
        "我们学习汉语。",  # Verb-object compound
    ]
    
    # Record start time
    start_time = datetime.now()
    timestamp = start_time.strftime("%Y-%m-%d %H:%M:%S")
    
    print("CHINESE MORPHOLOGICAL ANALYZER - TEST CASES\n")
    print("=" * 70)
    print(f"Run Time: {timestamp}")
    print("=" * 70)
    
    # Open file for writing all results
    output_filename = f"test_results_{start_time.strftime('%Y%m%d_%H%M%S')}.txt"
    
    with open(output_filename, 'w', encoding='utf-8') as f:
        # Write header to file
        f.write("=" * 70 + "\n")
        f.write("CHINESE MORPHOLOGICAL ANALYZER - TEST CASES\n")
        f.write("=" * 70 + "\n")
        f.write(f"Run Time: {timestamp}\n")
        f.write(f"Total Test Cases: {len(test_sentences)}\n")
        f.write("=" * 70 + "\n\n")
        
        # Process each test case
        for i, sentence in enumerate(test_sentences, 1):
            print(f"\nTest Case {i}:")
            print("-" * 70)
            
            # Analyze
            analysis = analyzer.analyze(sentence, detailed=True)
            
            # Format output
            output = analyzer.format_output(analysis, format_type="detailed")
            
            # Print to console
            print(output)
            
            # Write to file
            f.write(f"\nTest Case {i}:\n")
            f.write("-" * 70 + "\n")
            f.write(output)
            f.write("\n")
        
        # JSON export example
        print("\n\nJSON EXPORT EXAMPLE:")
        print("-" * 70)
        sample_analysis = analyzer.analyze("我买了三本书", detailed=True)
        # Convert dataclass objects to dict for JSON serialization
        json_safe = {
            "original_text": sample_analysis["original_text"],
            "variant": sample_analysis["variant"],
            "region": sample_analysis["region"],
            "segmentation": sample_analysis["segmentation"]
        }
        json_output = json.dumps(json_safe, ensure_ascii=False, indent=2)
        print(json_output)
        
        # Write JSON example to file
        f.write("\n\n" + "=" * 70 + "\n")
        f.write("JSON EXPORT EXAMPLE:\n")
        f.write("-" * 70 + "\n")
        f.write(json_output)
        f.write("\n" + "=" * 70 + "\n")
        
        # Write footer with completion time
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        f.write(f"\nAnalysis completed at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total duration: {duration:.2f} seconds\n")
    
    # Print success message
    print(f"\n{'=' * 70}")
    print(f"✓ All test results saved to: {output_filename}")
    print(f"✓ Analysis completed in {duration:.2f} seconds")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()