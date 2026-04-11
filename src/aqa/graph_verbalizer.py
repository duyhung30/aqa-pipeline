from abc import ABC, abstractmethod
from typing import List, Dict, Tuple
from collections import defaultdict

class TripletVerbalizer:
    def __init__(self, delimiter=None, merge_delimiter=None):
        """
        Initialize the TripletGVerbalizer instance.
        """
        self.delimiter = delimiter if delimiter is not None else '->'
        self.merge_delimiter = merge_delimiter if merge_delimiter is not None else '|'

    # def _format_entity(self, qid, label):
    #     """Format entity: 'Label [QID]'"""
    #     return f"{label} [{qid}]"
    #
    def verbalize(self, triplets):
        """
        Convert graph edges into natural language format using triplets. (src -> rel -> dst)
        """

        return [f"{triplet[0]} {self.delimiter} {triplet[1]} {self.delimiter} {triplet[2]}" for triplet in triplets]
        # result = []
        # for qid_t, label_t in triplets:
        #     head = self._format_entity(qid_t[0], label_t[0])
        #     # rel = self._format_entity(qid_t[1], label_t[1])
        #     rel = label_t[1]
        #     tail = self._format_entity(qid_t[2], label_t[2])
        #     result.append(f"{head} {self.delimiter} {rel} {self.delimiter} {tail}")
        #
        # return result


    def verbalize_relations(self, triplets):
        """
        Return relation descriptions only. (rel)
        """
        return [f"{triplet[1]}" for triplet in triplets]
        # result = []
        # for qid_t, label_t in triplets:
        #     result.append(label_t[1])
        #
        # return result

    def verbalize_head_relations(self, triplets):
        """
        Return head and relation descriptions. (src -> rel)
        """
        return [f"{triplet[0]} {self.delimiter} {triplet[1]}" for triplet in triplets]
        # result = []
        # for qid_t, label_t in triplets:
        #     head = self._format_entity(qid_t[0], label_t[0])
        #     rel = label_t[1]
        #     result.append(f"{head} {self.delimiter} {rel}")
        #
        # return result

    def verbalize_merge_triplets(self, triplets, max_retain_num=-1):
        """
        Merge tails of triplets with the same head and relation and verbalize. (src -> rel -> dst1 | dst2 | dst3)
        """
        head_relations = set(self.verbalize_head_relations(triplets))
        return_set = defaultdict(list)
        for triplet in triplets:
            if f"{triplet[0]} {self.delimiter} {triplet[1]}" in head_relations:
                return_set[f"{triplet[0]} {self.delimiter} {triplet[1]}"].append(triplet[2])

        # for qid_t, label_t in triplets:
        #     head = self._format_entity(qid_t[0], label_t[0])
        #     rel = label_t[1]
        #     tail = self._format_entity(qid_t[2], label_t[2])
        #
        #     key = f"{head} {self.delimiter} {rel}"
        #     if key in head_relations:
        #         return_set[key].append(tail)

        context_list = []
        for key in return_set:
            tails = return_set[key]
            if max_retain_num > 0 and len(tails) > max_retain_num:
                import random
                tails = random.sample(tails, max_retain_num)
            tail = f" {self.merge_delimiter} ".join(tails)
            context_list.append(f"{key} {self.delimiter} {tail}")
        return context_list


class GraphVerbalizer:
    """
    A verbalizer that converts graph paths into natural language descriptions.
    This class handles both single-hop and multi-hop paths, with support for
    merging and formatting path components.
    """

    def __init__(self, graph_verbalizer=None, delimiter=None, merge_delimiter=None):
        """
        Initialize the PathVerbalizer.

        Args:
            graph_verbalizer: Optional verbalizer for handling individual triplets.
                Defaults to TripletGVerbalizer.
            delimiter: String to use as delimiter between path components.
                Defaults to '->'.
            merge_delimiter: String to use when merging multiple relations.
                Defaults to '>'.
        """
        self.graph_verbalizer = graph_verbalizer if graph_verbalizer is not None else TripletVerbalizer()
        self.delimiter = delimiter if delimiter is not None else '->'
        self.merge_delimiter = merge_delimiter if merge_delimiter is not None else '>'

    def verbalize_relations(self, triplets):
        return self.graph_verbalizer.verbalize_relations(triplets)

    def verbalize_merge_triplets(self, triplets):
        return self.graph_verbalizer.verbalize_merge_triplets(triplets)

    def _verbalize_single_path(self, path: List) -> Tuple[str, bool]:
        """
        Convert a single path into a verbalized format.

        Args:
            path: List of triplets representing a path

        Returns:
            Tuple[str, bool]: Verbalized path and whether it's a single-hop path
        """

        graph_path_verb = ""
        single_hop = False

        for triplet in path:
            if not graph_path_verb:
                graph_path_verb = f"{triplet[0]} {self.delimiter} {triplet[1]} {self.delimiter} {triplet[2]}"
                single_hop = True
            else:
                graph_path_verb += f"{self.delimiter} {triplet[1]} {self.delimiter} {triplet[2]}"
                single_hop = False
        #
        # for qid_t, label_t in path:
        #     head = self.graph_verbalizer._format_entity(qid_t[0], label_t[0])
        #     rel = label_t[1]
        #     tail = self.graph_verbalizer._format_entity(qid_t[2], label_t[2])
        #     if not graph_path_verb:
        #         graph_path_verb = f"{head} {self.delimiter} {rel} {self.delimiter} {tail}"
        #         single_hop = True
        #     else:
        #         graph_path_verb += f"{self.delimiter} {rel} {self.delimiter} {tail}"
        #         single_hop = False
        return graph_path_verb, single_hop

    def _split_path_components(self, path_verb: str, single_hop: bool) -> List[str]:
        """
        Split a verbalized path into its components.

        Args:
            path_verb: Verbalized path string.
            single_hop: Whether this is a single-hop path.

        Returns:
            List[str]: List containing [start, mid, end] components.
        """
        components = path_verb.split(f" {self.delimiter} ")
        start = components[0]
        mid = components[1:-1]
        end = components[-1]

        if not single_hop:
            mid = f" {self.merge_delimiter} ".join(mid)
        else:
            mid = mid[0]

        return [start, mid, end]

    def verbalize(self, graph_paths: List[List]) -> List[str]:
        """
        Convert graph paths into natural language descriptions.

        Args:
            graph_paths: List of graph paths to verbalize, where each path is a
                sequence of triplets (head, relation, tail).

        Returns:
            List[str]: List of natural language descriptions of the graph paths.

        Raises:
            ValueError: If any path contains invalid triplets.
        """
        if not graph_paths:
            return []

        graph_paths_verbalized = []
        for path in graph_paths:
            try:
                # Verbalize the path
                path_verb, single_hop = self._verbalize_single_path(path)
                
                # Split into components and add to list
                components = self._split_path_components(path_verb, single_hop)
                graph_paths_verbalized.append(components)
            except ValueError as e:
                print(f"Warning: Skipping invalid path: {str(e)}")
                continue

        # Merge paths with same head and relation
        return self.graph_verbalizer.verbalize_merge_triplets(graph_paths_verbalized)



        







