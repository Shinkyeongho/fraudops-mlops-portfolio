"""Who may import whom. The rules are written in study/__init__.py."""

import ast
from pathlib import Path

import pytest

STUDY = Path(__file__).resolve().parents[1]
INDEPENDENT = {'study.folders', 'study.periods', 'study.resample', 'study.metrics', 'study.recheck'}
TOPICS = ('study.timing', 'study.trust', 'study.repeat')
CHECKS = sorted(STUDY.glob('0*/src/verify*.py'))


def own_imports(path: Path) -> set[str]:
    """Imported modules of this study, also those inside functions."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found |= {name.name for name in node.names}
        elif isinstance(node, ast.ImportFrom):
            modules = {f'{node.module}.{name.name}' for name in node.names}
            found |= {name for name in modules if exists(name)} or {node.module}
    return {name for name in found if name.split('.')[0] == 'study' or (path.parent / f'{name}.py').exists()}


def exists(module: str) -> bool:
    path = STUDY / module.replace('.', '/')
    return path.with_suffix('.py').exists() or (path / '__init__.py').exists()


def modules() -> dict[str, Path]:
    return {'.'.join(path.relative_to(STUDY).with_suffix('').parts).removesuffix('.__init__'): path
            for path in (STUDY / 'study').rglob('*.py')}


@pytest.mark.parametrize('path', CHECKS, ids=lambda path: path.stem)
def test_second_checks_use_no_code_of_the_first_calculation(path):
    assert own_imports(path) <= {'study.folders', 'study.recheck'}


def test_shared_basics_do_not_know_the_project_code():
    for name in INDEPENDENT:
        assert own_imports(modules()[name]) <= INDEPENDENT, name


def test_topics_do_not_import_each_other_and_shared_modules_import_no_topic():
    for name, path in modules().items():
        own_topic = next((topic for topic in TOPICS if name.startswith(topic)), None)
        for used in own_imports(path):
            assert not used.startswith(tuple(topic for topic in TOPICS if topic != own_topic)), f'{name} -> {used}'


def test_topic_3_reads_its_own_copy_of_the_project_code():
    sources = [path for name, path in modules().items() if name.startswith('study.repeat')]
    for path in [*sources, *(STUDY / '03-safe-repeat/src').glob('*.py')]:
        assert 'study.project' not in own_imports(path), path.name
