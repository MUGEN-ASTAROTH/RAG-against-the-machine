from typing import Any, Callable, Sequence

from src.models.schemas import Chunk


class ContextAugmenter:
    """Assemble retrieved chunks into bounded prompts for generation."""

    def __init__(self, max_tokens: int = 4000) -> None:
        """Initialize the context augmenter with a token budget.

        Args:
            max_tokens: Maximum total tokens allowed for formatted context.
        """
        self._max_tokens = max_tokens

    def format_context(
        self,
        sources: Sequence[Chunk],
        tokenizer: Callable[[str], list[int]],
    ) -> str:
        """Format and deduplicate chunks within the token budget.

        Args:
            sources: Ranked retrieved Chunk objects.
            tokenizer: Callable encoding a string into token IDs.

        Returns:
            Formatted context string containing file headers and snippets.
        """
        if not sources:
            return ""

        formated_context: dict[str, list[list[Any]]] = dict()
        tokens_counter = 0
        for chunk in sources:
            chunk_tokens = len(tokenizer(chunk.content))
            if (
                tokens_counter + chunk_tokens > self._max_tokens
                and tokens_counter > 0
            ):
                break
            cur_start = chunk.first_character_index
            cur_end = chunk.last_character_index
            if chunk.file_path in formated_context:
                prev_start, prev_end = formated_context[chunk.file_path][-1][1]
                if (
                    prev_start < cur_start <= prev_end
                    or cur_start == prev_end + 1
                ):
                    overlapping_start = cur_start - prev_start
                    prev_text = formated_context[chunk.file_path][-1][0]
                    new_content = prev_text[:overlapping_start] + chunk.content
                    formated_context[chunk.file_path][-1] = [
                        new_content,
                        (prev_start, cur_end),
                    ]
                else:
                    formated_context[chunk.file_path].append(
                        [chunk.content, (cur_start, cur_end)]
                    )
            else:
                s, e = chunk.first_character_index, chunk.last_character_index
                formated_context[chunk.file_path] = [[chunk.content, (s, e)]]
            tokens_counter += chunk_tokens

        context = ''
        idx = 1
        for chunk_file, data in formated_context.items():
            for content, offsets in data:
                header = (
                    f"[{idx}] {chunk_file} "
                    f"(start offset: {offsets[0]}, end offset: {offsets[1]})\n"
                )
                body = f"{content}{'\n' if not content.endswith('\n') else ''}"
                context += header + body
                idx += 1

        return context

    def build_messages(self, query: str, context: str) -> list[dict[str, str]]:
        """Build system and user chat messages for grounded generation.

        Args:
            query: User question string.
            context: Formatted retrieval context passed to the assistant.

        Returns:
            List of chat message dictionaries with role and content keys.
        """
        system_prompt = (
            "You are a concise technical assistant for the vLLM codebase. "
            "Answer using ONLY the provided context snippets. "
            "Mention the relevant file path when helpful. "
            "If the context does not contain the answer, "
            "say so clearly and do not guess."
        )

        if not context.strip():
            user_prompt = (
                f"No relevant context was found.\n\nQuestion: {query}"
            )
        else:
            user_prompt = (
                f"Context:\n{context}\n"
                f"---\n"
                f"Question: {query}"
            )

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
