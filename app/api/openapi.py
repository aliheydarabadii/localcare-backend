AUDIO_UPLOAD_OPENAPI_EXTRA = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "additionalProperties": False,
                    "properties": {
                        "file": {
                            "type": "string",
                            "format": "binary",
                            "description": (
                                "Audio file. Supported extensions: wav, mp3, "
                                "m4a, webm, ogg."
                            ),
                        }
                    },
                }
            }
        },
    }
}
