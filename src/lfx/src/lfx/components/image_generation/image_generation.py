"""Multi-provider Image Generation component for Langflow."""

from __future__ import annotations

from lfx.custom.custom_component.component import Component
from lfx.io import DropdownInput, IntInput, MessageTextInput, Output, SecretStrInput
from lfx.schema.data import Data


class ImageGenerationComponent(Component):
    """Generate images using multiple AI models (OpenAI, FLUX)."""

    display_name = "Image Generation"
    description = "Generate images from text prompts using OpenAI DALL-E or FLUX models."
    icon = "image"
    name = "ImageGeneration"

    inputs = [
        DropdownInput(
            name="model",
            display_name="Model",
            info="Select the image generation model to use",
            options=[
                "openai:gpt-image-1",
                "flux:flux-schnell",
            ],
            value="openai:gpt-image-1",
            required=True,
        ),
        MessageTextInput(
            name="prompt",
            display_name="Prompt",
            info="Text description of the image to generate (1-4000 characters for OpenAI, 1-5000 for FLUX)",
            required=True,
            tool_mode=True,
        ),
        SecretStrInput(
            name="openai_api_key",
            display_name="OpenAI API Key",
            info="Your OpenAI API key (required for OpenAI models)",
            required=False,
            value="OPENAI_API_KEY",
        ),
        SecretStrInput(
            name="flux_api_key",
            display_name="FLUX API Key",
            info="Your Replicate API token (required for FLUX models)",
            required=False,
            value="FLUX_API_KEY",
        ),
        MessageTextInput(
            name="size",
            display_name="Size/Aspect Ratio",
            info="Image size for OpenAI (1024x1024, 1792x1024, 1024x1792). Leave empty for FLUX to use width/height.",
            required=False,
            value="1024x1024",
        ),
        IntInput(
            name="width",
            display_name="Width",
            info="Image width in pixels (FLUX only, typically 256-1920)",
            required=False,
            advanced=True,
        ),
        IntInput(
            name="height",
            display_name="Height",
            info="Image height in pixels (FLUX only, typically 256-1920)",
            required=False,
            advanced=True,
        ),
        IntInput(
            name="num_images",
            display_name="Number of Images",
            info="Number of images to generate (default: 1)",
            value=1,
            required=False,
        ),
        MessageTextInput(
            name="negative_prompt",
            display_name="Negative Prompt",
            info="What to avoid in the generated image (FLUX only)",
            required=False,
            tool_mode=True,
            advanced=True,
        ),
        IntInput(
            name="seed",
            display_name="Seed",
            info="Random seed for reproducible generation (optional)",
            required=False,
            advanced=True,
        ),
        IntInput(
            name="guidance_scale",
            display_name="Guidance Scale",
            info="How closely to follow the prompt (FLUX only, typically 1-20)",
            required=False,
            advanced=True,
        ),
        MessageTextInput(
            name="openai_base_url",
            display_name="OpenAI Base URL",
            info="Custom OpenAI API base URL (optional)",
            required=False,
            advanced=True,
        ),
        MessageTextInput(
            name="flux_base_url",
            display_name="FLUX Base URL",
            info="Custom FLUX API base URL (optional)",
            required=False,
            advanced=True,
        ),
    ]

    outputs = [
        Output(display_name="Images", name="images", method="generate_images"),
    ]

    def generate_images(self) -> Data:
        """Generate images based on the selected model and parameters.

        Returns:
            Data object containing generated images and metadata

        Raises:
            ValueError: For validation errors
            ImportError: If required packages are missing
        """
        from .provider_registry import get_provider

        try:
            # Validate required API key based on model
            if self.model.startswith("openai:"):
                if not self.openai_api_key:
                    msg = "OpenAI API key is required for OpenAI models"
                    raise ValueError(msg)
            elif self.model.startswith("flux:"):
                if not self.flux_api_key:
                    msg = "FLUX API key is required for FLUX models"
                    raise ValueError(msg)

            # Get provider instance
            provider_config = {
                "openai_api_key": self.openai_api_key,
                "openai_base_url": self.openai_base_url,
                "flux_api_key": self.flux_api_key,
                "flux_base_url": self.flux_base_url,
            }
            provider = get_provider(self.model, **provider_config)

            # Build generation params
            gen_params = {}

            # Add size for OpenAI
            if self.model.startswith("openai:") and self.size:
                gen_params["size"] = self.size.strip()

            # Add width/height for FLUX
            if self.model.startswith("flux:"):
                if self.width:
                    gen_params["width"] = self.width
                if self.height:
                    gen_params["height"] = self.height

            # Common params
            if self.num_images:
                gen_params["num_images"] = self.num_images

            if self.negative_prompt:
                gen_params["negative_prompt"] = self.negative_prompt.strip()

            if self.seed is not None:
                gen_params["seed"] = self.seed

            if self.guidance_scale:
                gen_params["guidance_scale"] = self.guidance_scale

            # Generate images
            result = provider.generate(prompt=self.prompt.strip(), **gen_params)

            # Return normalized result
            return Data(data=result)

        except (ValueError, ImportError) as e:
            # Return error in data for UI display
            error_data = {
                "error": str(e),
                "success": False,
                "provider": self.model,
            }
            self.status = f"Error: {e!s}"
            return Data(data=error_data)
        except Exception as e:
            # Catch provider-specific errors
            error_data = {
                "error": f"Provider error: {e!s}",
                "success": False,
                "provider": self.model,
            }
            self.status = f"Error: {e!s}"
            return Data(data=error_data)
