"""DeepSketcher adapter for VLMEvalKit's local-model interface."""

from vlmeval.vlm.base import BaseModel

from .model import DEFAULT_MODEL, DeepSketcher, final_answer


class DeepSketcherChat(BaseModel):
    INTERLEAVE = True
    VIDEO_LLM = False
    is_api = False
    allowed_types = ["text", "image"]

    def __init__(
        self,
        model_path=DEFAULT_MODEL,
        *,
        revision=None,
        local_files_only=False,
        device=None,
        max_new_tokens=2048,
        max_edits=3,
        qformer_heads=28,
        editor_mode="learned",
        system_prompt=None,
        answer_only=True,
        return_trace=False,
    ):
        super().__init__()
        if max_new_tokens < 1 or max_edits < 0 or qformer_heads < 1:
            raise ValueError(
                "Expected positive max_new_tokens and qformer_heads, and max_edits >= 0."
            )
        self.generation_options = dict(
            max_new_tokens=max_new_tokens,
            max_edits=max_edits,
            system_prompt=system_prompt,
        )
        self.answer_only = answer_only
        self.return_trace = return_trace
        self.model_options = dict(
            checkpoint=model_path,
            device=device,
            qformer_heads=qformer_heads,
            use_editor=max_edits > 0,
            revision=revision,
            local_files_only=local_files_only,
            editor_mode=editor_mode,
        )
        self.model = None

    def generate_inner(self, message, dataset=None):
        if self.model is None:
            self.model = DeepSketcher(**self.model_options)
        response = self.model.generate_message(message, **self.generation_options)
        prediction = final_answer(response) if self.answer_only else response
        if self.return_trace:
            return {"prediction": prediction, "extra_records": {"response": response}}
        return prediction
