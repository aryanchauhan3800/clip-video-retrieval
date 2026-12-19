"""Extract a visual subject from free text and check it on an indexed preview."""
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageColor

DETECTOR = "IDEA-Research/grounding-dino-tiny"
WEIGHTS = "a2bb814dd30d776dcf7e30523b00659f4f141c71"


@dataclass(frozen=True)
class Subject:
    noun: str
    colors: tuple[str, ...] = ()
    bright: bool = False
    action: bool = False


def tagger():
    import nltk
    from nltk.tag import PerceptronTagger

    try:
        return PerceptronTagger()
    except LookupError:
        nltk.download("averaged_perceptron_tagger_eng", quiet=True, raise_on_error=True)
        return PerceptronTagger()


@lru_cache(maxsize=1)
def lexicon():
    import nltk
    from nltk.corpus import wordnet as wn
    try:
        wn.ensure_loaded()
    except LookupError:
        try:
            nltk.download("wordnet", quiet=True, raise_on_error=True)
            wn.ensure_loaded()
        except (LookupError, ValueError, OSError) as exc:
            raise RuntimeError("Cache English WordNet with python -m nltk.downloader wordnet") from exc
    return wn


@lru_cache(maxsize=4096)
def material(word):
    """A material before a noun describes the object. A material alone can be the target."""
    wn = lexicon()
    senses = wn.synsets(word, pos="n")
    if not senses:
        return False
    return (senses[0].lexname() == "noun.substance" or
            any(wn.synset("fabric.n.01") in sense.hypernyms() for sense in senses))


def object_required(subject):
    """Treat an unknown subject as concrete. A place or event can be a scene."""
    if subject.colors:
        return True
    senses = lexicon().synsets(subject.noun.split()[-1], pos="n")
    scene = {"noun.location", "noun.act", "noun.event", "noun.phenomenon", "noun.state"}
    return not senses or senses[0].lexname() not in scene


def extract_subject(text, tagger, *, refine=True):
    """Read the first noun group, preferring a direct object for a generic actor."""
    text = re.sub(r"^(find|show|locate|search for)( me)?\s+", "", text.lower().strip())
    words = re.findall(r"[a-z]+(?:-[a-z]+)*|[,;]", text)
    tags = tagger.tag(words)
    if refine:
        # A tagger can mistake the final noun of a material phrase for a
        # pronoun. Recover a dictionary noun only in that local context.
        for i, (word, tag) in enumerate(tags):
            if (i and tag in {"WP", "WDT", "JJ"} and tags[i-1][1].startswith("NN")
                    and material(words[i-1])
                    and lexicon().synsets(word, pos="n")):
                tags[i] = word, "NN"
    # The tagger sometimes treats a participle following a noun as another noun.
    def verb(i):
        word, tag = tags[i]
        if tag == "VBG" and i + 1 < len(tags) and tags[i+1][1].startswith("NN"):
            return False  # e.g. a dining room
        return tag.startswith("VB") or (
            word.endswith("ing") and i > 0 and tags[i-1][1].startswith(("NN", "JJ"))
            and (i + 1 == len(tags) or not tags[i+1][1].startswith("NN")))

    def group(start):
        phrase, colors = [], []
        for i in range(start, len(tags)):
            word, tag = tags[i]
            if word in ImageColor.colormap:
                colors.append(word)
            elif word == "or" and colors and not phrase:
                continue
            elif (verb(i) and (phrase or i > start and tags[i-1][1].startswith("JJ"))
                  or tag in {"IN", "TO", "CC", "RP", ",", ":"}):
                break
            elif tag.startswith("NN") or tag == "VBG":
                phrase.append(word)
        # Recover an adjective-tagged subject directly before a participle.
        if not phrase and start < len(tags):
            for i in range(start, len(tags)):
                word, tag = tags[i]
                if tag.startswith("JJ") and word not in colors:
                    phrase = [word]
                    break
                if verb(i) or tag == "IN":
                    break
        if refine:
            while len(phrase) > 1 and material(phrase[0]):
                phrase.pop(0)
        return " ".join(phrase), tuple(colors)

    noun, colors = group(0)
    if refine and "of" in words:
        # For collections like a row of seats, ground the items themselves.
        senses = lexicon().synsets(noun.replace(" ", "_"), pos="n")
        if senses and senses[0].lexname() == "noun.group":
            obj, shades = group(words.index("of") + 1)
            if obj:
                noun, colors = obj, shades
    actions = [i for i in range(len(tags)) if verb(i)]
    if noun in {"person", "people", "someone", "somebody", "man", "woman", "child", ""}:
        for i in actions:
            if i + 1 < len(tags) and tags[i+1][1] in {"DT", "PRP$"}:
                obj, shades = group(i + 1)
                if obj:
                    noun, colors = obj, shades
                    break
    if noun in {"someone", "somebody"}:
        noun = "person"
    return Subject(noun or text, colors, "bright" in words, bool(actions))


def color_share(image, colors, bright=False):
    """Fraction of box pixels supporting any alternative named color."""
    if not colors:
        return 1.0
    pixels = np.asarray(image.convert("HSV"), dtype=np.float32) / 255
    h, s, v = np.moveaxis(pixels, 2, 0)
    matches = np.zeros_like(h, dtype=bool)
    for color in colors:
        hue, saturation, value = np.array(ImageColor.getcolor(color, "HSV")) / 255
        if saturation < .15:
            # Achromatic colors have no stable hue. Allow shadow and camera tint.
            matches |= (s < .30) & (np.abs(v - value) <= .30)
        else:
            distance = np.abs(h - hue)
            matches |= ((np.minimum(distance, 1 - distance) <= 22 / 360)
                        & (s >= (.45 if bright else .25))
                        & (v >= (.5 if bright else .12)))
    return float(matches.mean())


class Grounder:
    """Open-vocabulary box proposals scored only on the subject tokens."""
    def __init__(self, device):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        # The deformable attention layers have a large temporary footprint on MPS.
        self.device = "cuda" if device == "cuda" else "cpu"
        if self.device == "cpu":
            torch.set_num_threads(min(torch.get_num_threads(), 4))
        try:
            self.processor = AutoProcessor.from_pretrained(DETECTOR, revision=WEIGHTS, use_fast=False)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
                DETECTOR, revision=WEIGHTS).eval().to(self.device)
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"Unable to load {DETECTOR}@{WEIGHTS}. Check network access or cache "
                "the pinned processor and weights before running offline."
            ) from exc

        self.set_cache_size(96)

    def set_cache_size(self, size):
        # Scope to a single detector and cap the retained RGB buffers. Never
        # cache a query, rank, color decision, timestamp or final answer.
        self._infer = lru_cache(maxsize=size)(self._forward)

    def proposals(self, image, labels):
        """Ground independent noun phrases together, scoring their own token spans."""
        labels = tuple(dict.fromkeys(labels))
        rgb = image.convert('RGB') if image.mode != 'RGB' else image
        return dict(zip(labels, self._infer(rgb.size, rgb.tobytes(), labels), strict=True))

    def _forward(self, size, pixels, labels):
        import torch
        image = Image.frombytes("RGB", size, pixels)
        prompt = ". ".join(labels) + "."
        inputs = self.processor(images=image, text=prompt, return_tensors="pt",
                                images_kwargs={"do_resize": False}).to(self.device)
        tokens = inputs.input_ids[0].tolist()
        result, start = [], 1
        with torch.inference_mode():
            output = self.model(**inputs)
            for label in labels:
                ids = self.processor.tokenizer(label, add_special_tokens=False).input_ids
                end = start + len(ids)
                if not ids or tokens[start:end] != ids:
                    # Never assign the following phrase's detection to this one.
                    result.extend([()] * (len(labels) - len(result)))
                    break
                probs = output.logits[0, :, start:end].sigmoid().mean(dim=-1)
                values, rows = probs.topk(10)
                boxes = output.pred_boxes[0, rows].cpu().tolist()
                candidates = []
                for score, (cx, cy, w, h) in zip(values.tolist(), boxes):
                    x0, y0 = max(0, round((cx-w/2)*image.width)), max(0, round((cy-h/2)*image.height))
                    x1, y1 = min(image.width, round((cx+w/2)*image.width)), min(image.height, round((cy+h/2)*image.height))
                    if x1 > x0 and y1 > y0:
                        candidates.append(((x0, y0, x1, y1), round(score, 6)))
                result.append(tuple(candidates))
                start = end + 1  # separating period
        return tuple(result)

    def boxes(self, image, subject):
        labels = (subject.noun, "person")
        return [dict(confidence=score, color_share=round(color_share(
            image.crop(box), subject.colors, subject.bright), 6), box=box)
            for box, score in self.proposals(image, labels)[subject.noun]]
