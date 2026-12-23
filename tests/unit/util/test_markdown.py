from rag.utils.markdown import (
    iter_code_fenced_lines,
    strip_html_comments_outside_code,
)


class TestStripHtmlComments:
    def test_removes_comment_outside_code(self) -> None:
        text = "Intro <!-- note --> end."

        assert strip_html_comments_outside_code(text) == "Intro  end."

    def test_removes_multiline_comment(self) -> None:
        text = "a\n<!-- one\ntwo -->\nb\n"

        assert strip_html_comments_outside_code(text) == "a\n\nb\n"

    def test_preserves_comment_in_simple_fence(self) -> None:
        text = "```\n<!-- keep -->\n```\n"

        assert strip_html_comments_outside_code(text) == text

    def test_longer_outer_fence_keeps_inner_backticks(self) -> None:
        # A 4-backtick block contains a literal 3-backtick block; the inner
        # ``` must not close the outer fence, so the comment survives.
        text = "````\n```\n<!-- keep -->\n```\n````\n"

        assert strip_html_comments_outside_code(text) == text

    def test_info_string_line_does_not_close_fence(self) -> None:
        # ```yaml inside an open block has an info string, so it is not a close.
        text = "```text\n```yaml\n<!-- keep -->\n```\n"

        assert strip_html_comments_outside_code(text) == text

    def test_closing_fence_may_be_longer_than_opening(self) -> None:
        text = "```\n<!-- keep -->\n````\n"

        assert strip_html_comments_outside_code(text) == text


class TestIterCodeFencedLines:
    def test_marks_code_and_prose(self) -> None:
        text = "prose\n```\ncode\n```\nmore\n"

        flags = [in_code for _, in_code in iter_code_fenced_lines(text)]

        assert flags == [False, True, True, True, False]

    def test_trailing_content_after_backticks_is_not_a_close(self) -> None:
        text = "```\n``` trailing\nstill code\n```\n"

        flags = [in_code for _, in_code in iter_code_fenced_lines(text)]

        # Only the final bare ``` closes; the "``` trailing" line stays in code.
        assert flags == [True, True, True, True]

    def test_unterminated_fence_runs_to_end(self) -> None:
        text = "```\ncode\nno close\n"

        flags = [in_code for _, in_code in iter_code_fenced_lines(text)]

        assert flags == [True, True, True]

    def test_tilde_fence(self) -> None:
        text = "~~~\ncode\n~~~\n"

        flags = [in_code for _, in_code in iter_code_fenced_lines(text)]

        assert flags == [True, True, True]
