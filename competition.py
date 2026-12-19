"""Compare an ambiguous detector box with a fixed vocabulary using CLIP."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from grounding import lexicon


@lru_cache(maxsize=512)
def broader_terms(noun):
    """Do not penalize a specific term because its synonym or parent also fits."""
    wn = lexicon()
    senses = wn.synsets(noun.replace(" ", "_"), pos="n")
    names = {noun}
    if senses:
        first = senses[0]
        for node in [first, *first.closure(lambda s: s.hypernyms())]:
            names.update(n.replace("_", " ").lower() for n in node.lemma_names())
    return names


class LabelBank:
    def __init__(self, encoder):
        self.encoder = encoder
        self.labels = Path(__file__).with_name("coco_labels.txt").read_text().splitlines()
        prompts = [f"a photo of a {name}." for name in self.labels]
        self.vectors = np.concatenate([encoder.texts(prompts[i:i+16])
                                       for i in range(0, len(prompts), 16)])

    def compare(self, image, box, noun, concept):
        region = self.encoder.images([image.crop(box)])[0]
        alternatives = self.vectors @ region
        excluded = broader_terms(noun)
        eligible = [i for i, name in enumerate(self.labels) if name not in excluded]
        other = max(eligible, key=lambda i: alternatives[i])
        target, rival = float(region @ concept), float(alternatives[other])
        return dict(target=round(target, 6), rival=self.labels[other],
                    rival_score=round(rival, 6), margin=round(target-rival, 6))
