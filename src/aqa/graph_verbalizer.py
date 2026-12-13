from collections import defaultdict


class TripletVerbalizer:
    def __init__(self, delimiter=None, merge_delimiter=None):
        """Initialize the TripletVerbalizer instance."""
        self.delimiter = delimiter if delimiter is not None else '->'
        self.merge_delimiter = merge_delimiter if merge_delimiter is not None else '|'

    def verbalize_relations(self, triplets):
        """Return relation descriptions only. (rel)"""
        return [f"{triplet[1]}" for triplet in triplets]

    def verbalize_merge_triplets(self, triplets):
        """Merge tails of triplets with the same head and relation and verbalize. (src -> rel -> dst1 | dst2 | dst3)"""
        grouped = defaultdict(list)
        for head, rel, tail in triplets:
            grouped[f"{head} {self.delimiter} {rel}"].append(tail)

        return [
            f"{key} {self.delimiter} {f' {self.merge_delimiter} '.join(tails)}"
            for key, tails in grouped.items()
        ]
