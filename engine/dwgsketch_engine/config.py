"""Параметры стилей. Все длины заданы для эталонной картинки 1280 px по длинной стороне
и пересчитываются под рабочий размер (scaled). Значения — стартовые, подбираются по превью (SPEC §12)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

Polyline = list[tuple[float, float]]
REF_SIZE = 1280.0

# Проходы штриховки: (угол°, смещения линий в долях шага, порог тона). Линия рисуется там, где тон темнее
# порога: плотность набирается постепенно, а тёмные места получают перекрёстные группы.
PASSES: tuple[tuple[float, tuple[float, ...], float], ...] = (
    # семейство A (45°): каждый уровень вдвое чаще предыдущего — плотность набирается постепенно
    (45.0, (0.0,), 0.90),
    (45.0, (0.5,), 0.78),
    (45.0, (0.25, 0.75), 0.65),
    (45.0, (0.125, 0.375, 0.625, 0.875), 0.52),
    # семейство B (135°): перекрёстная штриховка теней
    (135.0, (0.0,), 0.60),
    (135.0, (0.5,), 0.46),
    (135.0, (0.25, 0.75), 0.34),
    # семейство C: глубокие тени
    (8.0, (0.0,), 0.26),
    (82.0, (0.5,), 0.16),
)

# Уровни детализации 1..7 (6–7 — «максимум»: долго, тяжёлый DWG): множитель порогов края, сглаживание, множитель минимальной длины,
# рабочий размер (длинная сторона, px), число проходов штриховки.
DETAIL = {
    1: {"edge": 1.7, "sigma": 2.0, "minlen": 2.2, "size": 1200, "passes": 2},
    2: {"edge": 1.3, "sigma": 1.6, "minlen": 1.5, "size": 1600, "passes": 3},
    3: {"edge": 1.0, "sigma": 1.2, "minlen": 1.0, "size": 2000, "passes": 5},
    4: {"edge": 0.55, "sigma": 0.9, "minlen": 0.5, "size": 3600, "passes": 9, "hatch": 0.75, "clahe": True},
    5: {"edge": 0.3, "sigma": 0.7, "minlen": 0.3, "size": 5120, "passes": 9, "hatch": 0.55, "clahe": True},
    6: {"edge": 0.2, "sigma": 0.6, "minlen": 0.2, "size": 6400, "passes": 9, "hatch": 0.42, "clahe": True},
    7: {"edge": 0.12, "sigma": 0.5, "minlen": 0.14, "size": 8000, "passes": 9, "hatch": 0.32, "clahe": True},
}


@dataclass(frozen=True)
class StyleConfig:
    # Контуры
    edge_sigma: float = 1.2
    canny_low: float = 0.04          # доли от 99.5-го перцентиля градиента
    canny_high: float = 0.11
    contour_min_len: float = 24.0
    detail_min_len: float = 11.0
    contour_strength: float = 0.12
    local_contrast: bool = False     # CLAHE перед поиском краёв: проявляет фактуру
    smooth_sigma: float = 1.6        # сглаживание координат цепочки, в точках
    simplify_eps: float = 0.45
    straight_eps: float = 1.1        # отклонение, при котором участок считается прямым
    straight_min_len: float = 36.0
    # Тон и штриховка
    tone_blur: float = 3.2
    passes: tuple[tuple[float, tuple[float, ...], float], ...] = PASSES[:5]
    hatch_spacing: float = 12.0      # шаг самого редкого уровня; уровни иерархии — в 2, 4, 8 раз чаще
    hatch_gap: float = 40.0          # разрывы короче перекрываются: линия идёт сквозь
    hatch_max_run: float = 0.0       # >0: штрих режется на группы такой длины (скетч)
    hatch_min_run: float = 60.0      # короткие обрывки не рисуем
    variable_width: bool = False     # гравюра: ширина штриха зависит от тона и сужается к концам
    glass_sets: bool = False         # скетч: диагональные «блики» в тёмных проёмах (стекло)
    arch_lines: bool = False         # здание рисуется чёткими прямыми (LSD), а не контурами Canny
    dash_ground: bool = False        # земля/вода штрихами с разрывами (иначе длинные линии)
    overshoot: float = 0.0           # скетч: перелёт прямых линий за край, px
    double_line: float = 0.0         # скетч: доля длинных линий, обведённых второй раз
    hatch_jitter: float = 1.5        # разброс концов штрихов
    hatch_angle_jitter: float = 1.2  # разброс угла, °
    hatch_spacing_jitter: float = 0.12
    hatch_wobble: float = 0.5        # амплитуда «дрожи руки», px
    veg_size: float = 6.0            # размер петли «каракулей» зелени, px
    veg_levels: int = 3              # уровни «каракулей» зелени (0 — без)
    # Лимиты
    max_vertices: int = 900_000
    work_size: int = 2000

    def scaled(self, k: float) -> StyleConfig:
        """Пересчёт пиксельных величин с эталонного размера на рабочий (k = work_long / 1280)."""
        return replace(
            self, edge_sigma=self.edge_sigma * k, contour_min_len=self.contour_min_len * k,
            detail_min_len=self.detail_min_len * k, smooth_sigma=self.smooth_sigma * k,
            simplify_eps=self.simplify_eps * k, straight_eps=self.straight_eps * k,
            straight_min_len=self.straight_min_len * k, tone_blur=self.tone_blur * k,
            hatch_spacing=self.hatch_spacing * k, hatch_min_run=self.hatch_min_run * k, hatch_gap=self.hatch_gap * k,
            hatch_max_run=self.hatch_max_run * k,
            veg_size=self.veg_size * k, hatch_jitter=self.hatch_jitter * k, overshoot=self.overshoot * k, hatch_wobble=self.hatch_wobble * k,
        )


STYLES: dict[str, StyleConfig] = {
    "engrave": StyleConfig(arch_lines=True, veg_levels=2),
    "sketch": StyleConfig(
        canny_low=0.08, canny_high=0.2, contour_min_len=36.0, detail_min_len=24.0,
        passes=((45.0, (0.0,), 0.86), (45.0, (0.5,), 0.7), (135.0, (0.0,), 0.5), (45.0, (0.25, 0.75), 0.38)),
        hatch_spacing=24.0, hatch_wobble=0.9, hatch_angle_jitter=2.0, veg_levels=1,
        hatch_max_run=75.0, hatch_min_run=22.0, hatch_gap=8.0, hatch_jitter=-6.0, overshoot=7.0, double_line=0.18,
        arch_lines=True, dash_ground=True, veg_size=8.0, glass_sets=True,
    ),
    # «Контур»: чистая линейная графика, почти без тона — для лёгких презентационных листов
    "outline": StyleConfig(
        canny_low=0.07, canny_high=0.18, contour_min_len=40.0, detail_min_len=30.0,
        passes=((45.0, (0.0,), 0.28),), arch_lines=True, dash_ground=True, hatch_spacing=30.0, hatch_wobble=0.3, veg_levels=0, hatch_min_run=40.0,
    ),
}

DENSITY = {"light": 1.6, "normal": 1.0, "dense": 0.7}


def make_config(style: str, density: str, detail: int = 3) -> StyleConfig:
    """Итоговый конфиг в эталонных единицах; work_size — целевая длинная сторона."""
    if style not in STYLES:
        raise ValueError(f"Неизвестный стиль: {style}")
    if density not in DENSITY:
        raise ValueError(f"Неизвестная плотность: {density}")
    if detail not in DETAIL:
        raise ValueError("Детализация: число от 1 до 7")
    cfg, d = STYLES[style], DETAIL[detail]
    passes = cfg.passes if style != "engrave" else PASSES[: d["passes"]]
    if style != "engrave":
        passes = cfg.passes[: max(2, min(len(cfg.passes), d["passes"] - 1))]
    return replace(
        cfg,
        edge_sigma=cfg.edge_sigma * d["sigma"] / 1.2,
        canny_low=cfg.canny_low * d["edge"], canny_high=cfg.canny_high * d["edge"],
        contour_min_len=cfg.contour_min_len * d["minlen"], detail_min_len=cfg.detail_min_len * d["minlen"],
        contour_strength=cfg.contour_strength * min(1.0, d["edge"] + 0.2),
        hatch_spacing=cfg.hatch_spacing * DENSITY[density] * d.get("hatch", 1.0),
        local_contrast=bool(d.get("clahe", False)),
        passes=passes, work_size=d["size"],
    )


@dataclass
class Layer:
    id: str
    polylines: list[Polyline] = field(default_factory=list)
