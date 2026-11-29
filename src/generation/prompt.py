class ContextAugmenter:
    def __init__(self, max_tokens):
        self._max_tokens = max_tokens

    def format_context(sources):
        if not sources:
            return ""
        formated_context = dict()
        for chunk in sources:
            cur_start, cur_end = chunk.first_character_index, chunk.last_character_index
            if chunk.file_path in formated_context:
                prev_start, prev_end = formated_context[chunk.file_path][1]
                if prev_start < cur_start <= prev_end or cur_start == prev_end + 1:
                    overlapping_start = cur_start - prev_start
                    new_content = formated_context[chunk.file_path][0][:overlapping_start] + chunk.content
                    formated_context[chunk.file_path][0] = new_content
                    formated_context[chunk.file_path][1] = (prev_start, cur_end)
                else:
                    s, e = chunk.first_character_index, chunk.last_character_index
                    formated_context[chunk.file_path] = [chunk.content, (s, e)]

        return "".join(
            f"[{source_n + 1}] {file_name} ('start offset:' {data[1][0]} 'end offset:' {data[1][1]})\n{data[0]}{'\n' if data[data[1][1]] != '\n' else ''}"
            for source_n, (file_name, data) in enumerate(formated_context.items())
        )


    def build_prompt(query, context):
        pass
