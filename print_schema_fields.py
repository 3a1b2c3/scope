"""
Print all fields from pipeline schemas with their metadata.
Shows field types, defaults, constraints, and descriptions.
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from scope.core.pipelines.base_schema import BasePipelineConfig
from pydantic.fields import FieldInfo
from typing import get_origin, get_args
import json


def format_field_type(field_type) -> str:
    """Format type annotation for display."""
    origin = get_origin(field_type)

    if origin is None:
        # Simple type
        if hasattr(field_type, '__name__'):
            return field_type.__name__
        return str(field_type)

    # Generic type (list, dict, Optional, etc.)
    args = get_args(field_type)
    if origin is list:
        return f"list[{format_field_type(args[0]) if args else 'Any'}]"
    elif origin is dict:
        return f"dict[{format_field_type(args[0]) if args else 'Any'}, {format_field_type(args[1]) if len(args) > 1 else 'Any'}]"
    else:
        # Union types (including Optional)
        if args:
            type_strs = [format_field_type(arg) for arg in args if arg is not type(None)]
            if type(None) in args:
                return f"{' | '.join(type_strs)} | None"
            return ' | '.join(type_strs)

    return str(field_type)


def get_field_constraints(field_info: FieldInfo) -> dict:
    """Extract constraints from field metadata."""
    constraints = {}

    # Check for numeric constraints
    if hasattr(field_info, 'ge') and field_info.ge is not None:
        constraints['min'] = field_info.ge
    if hasattr(field_info, 'le') and field_info.le is not None:
        constraints['max'] = field_info.le
    if hasattr(field_info, 'gt') and field_info.gt is not None:
        constraints['greater_than'] = field_info.gt
    if hasattr(field_info, 'lt') and field_info.lt is not None:
        constraints['less_than'] = field_info.lt

    # Check for string constraints
    if hasattr(field_info, 'min_length') and field_info.min_length is not None:
        constraints['min_length'] = field_info.min_length
    if hasattr(field_info, 'max_length') and field_info.max_length is not None:
        constraints['max_length'] = field_info.max_length

    # Check for pattern
    if hasattr(field_info, 'pattern') and field_info.pattern is not None:
        constraints['pattern'] = field_info.pattern

    return constraints


def print_base_schema_fields():
    """Print all fields from BasePipelineConfig."""
    print("\n" + "="*80)
    print("BASE PIPELINE SCHEMA FIELDS")
    print("="*80)

    schema = BasePipelineConfig.model_json_schema()
    fields = BasePipelineConfig.model_fields

    for field_name, field_info in fields.items():
        print(f"\n{field_name}:")
        print(f"  Type: {format_field_type(field_info.annotation)}")
        print(f"  Default: {field_info.default}")

        constraints = get_field_constraints(field_info)
        if constraints:
            print(f"  Constraints: {constraints}")

        if field_info.description:
            print(f"  Description: {field_info.description}")


def print_pipeline_fields(pipeline_name: str, config_class):
    """Print fields for a specific pipeline."""
    print(f"\n{'='*80}")
    print(f"PIPELINE: {pipeline_name}")
    print(f"{'='*80}")

    # Print class metadata
    print(f"\nMetadata:")
    print(f"  ID: {config_class.pipeline_id}")
    print(f"  Name: {config_class.pipeline_name}")
    print(f"  Description: {config_class.pipeline_description}")
    print(f"  Supported Modes: {list(config_class.modes.keys())}")
    print(f"  Supports LoRA: {config_class.supports_lora}")
    print(f"  Supports VACE: {config_class.supports_vace}")
    print(f"  Supports Quantization: {config_class.supports_quantization}")

    # Print fields
    print(f"\nFields:")
    fields = config_class.model_fields

    for field_name, field_info in fields.items():
        print(f"\n  {field_name}:")
        print(f"    Type: {format_field_type(field_info.annotation)}")
        print(f"    Default: {field_info.default}")

        constraints = get_field_constraints(field_info)
        if constraints:
            print(f"    Constraints: {constraints}")

        if field_info.description:
            print(f"    Description: {field_info.description}")


def get_all_pipeline_configs():
    """Manually import all pipeline configs."""
    from scope.core.pipelines import (
        LongLiveConfig,
        StreamDiffusionV2Config,
        KreaRealtimeVideoConfig,
        PassthroughConfig,
        RewardForcingConfig,
        MemFlowConfig,
        VideoDepthAnythingConfig,
        RIFEConfig,
    )

    return {
        "longlive": LongLiveConfig,
        "streamdiffusionv2": StreamDiffusionV2Config,
        "krea_realtime_video": KreaRealtimeVideoConfig,
        "passthrough": PassthroughConfig,
        "reward_forcing": RewardForcingConfig,
        "memflow": MemFlowConfig,
        "video_depth_anything": VideoDepthAnythingConfig,
        "rife": RIFEConfig,
    }


def print_all_pipelines():
    """Print fields from all available pipelines."""
    try:
        pipelines = get_all_pipeline_configs()

        for pipeline_id, config_class in pipelines.items():
            print_pipeline_fields(pipeline_id, config_class)
    except Exception as e:
        print(f"Error loading pipelines: {e}")
        print("Showing base schema only...")


def print_json_schema(pipeline_name: str = None):
    """Print JSON schema for a pipeline or base config."""
    print("\n" + "="*80)
    if pipeline_name:
        print(f"JSON SCHEMA: {pipeline_name}")
    else:
        print("JSON SCHEMA: Base Pipeline Config")
    print("="*80)

    if pipeline_name:
        try:
            pipelines = get_all_pipeline_configs()
            config_class = pipelines.get(pipeline_name)
            if config_class:
                schema = config_class.get_schema_with_metadata()
            else:
                print(f"Pipeline '{pipeline_name}' not found")
                return
        except Exception as e:
            print(f"Error: {e}")
            return
    else:
        schema = BasePipelineConfig.model_json_schema()

    print(json.dumps(schema, indent=2))


def print_gui_mapping():
    """Print how field types map to GUI components."""
    print("\n" + "="*80)
    print("FIELD TYPE -> GUI COMPONENT MAPPING")
    print("="*80)

    mappings = [
        ("int (with ge/le)", "Number Input with +/- buttons", "height, width, seed"),
        ("float (0.0-1.0)", "Slider with Input field", "noise_scale, vace_context_scale"),
        ("bool", "Toggle ON/OFF button", "manage_cache, noise_controller"),
        ("list[int]", "Custom multi-step slider", "denoising_steps"),
        ("str (with enum)", "Select dropdown", "vae_type, quantization"),
        ("list[str]", "Multi-select / Tag input", "ref_images, preprocessor_ids"),
        ("CtrlInput", "Controller input config", "ctrl_input"),
    ]

    for field_type, gui_component, examples in mappings:
        print(f"\n{field_type}:")
        print(f"  -> GUI: {gui_component}")
        print(f"  Examples: {examples}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Print pipeline schema fields')
    parser.add_argument('--pipeline', type=str, help='Specific pipeline to show')
    parser.add_argument('--json', action='store_true', help='Show JSON schema')
    parser.add_argument('--all', action='store_true', help='Show all pipelines')
    parser.add_argument('--allfields', action='store_true', help='Show all fields from all pipeline schemas including base schema')
    parser.add_argument('--gui-mapping', action='store_true', help='Show GUI component mapping')
    parser.add_argument('--base', action='store_true', help='Show base schema only')

    args = parser.parse_args()

    if args.gui_mapping:
        print_gui_mapping()
    elif args.json:
        print_json_schema(args.pipeline)
    elif args.allfields:
        # Show all fields from all schemas comprehensively
        print_base_schema_fields()
        print_all_pipelines()
        print_gui_mapping()
    elif args.all:
        print_all_pipelines()
    elif args.pipeline:
        try:
            pipelines = get_all_pipeline_configs()
            config_class = pipelines.get(args.pipeline)
            if config_class:
                print_pipeline_fields(args.pipeline, config_class)
            else:
                print(f"Pipeline '{args.pipeline}' not found")
                print(f"Available pipelines: {', '.join(pipelines.keys())}")
        except Exception as e:
            print(f"Error: {e}")
    elif args.base:
        print_base_schema_fields()
    else:
        # Default: show base schema and GUI mapping
        print_base_schema_fields()
        print_gui_mapping()
