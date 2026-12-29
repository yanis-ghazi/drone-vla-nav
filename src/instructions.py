OBJECT_WORDS = {
    "car": ["car"],
    "tree": ["tree"],
    "building": ["building", "house"],
    "pool": ["pool", "swimming pool"],
    "person": ["person"],
    "bicycle": ["bike", "bicycle"],
}

TRAIN = {
    "goal": ["Go to {ref}", "Reach {ref}", "Navigate to {ref}", "Drive to {ref}",
             "Head to {ref}", "Move to {ref}", "Get to {ref}"],
    "region": {
        (0, 0): ["in the top left corner", "at the top left", "in the top-left"],
        (0, 1): ["at the top", "at the top of the image"],
        (0, 2): ["in the top right corner", "at the top right", "in the top-right"],
        (1, 0): ["on the left", "on the left side"],
        (1, 1): ["in the center", "in the middle"],
        (1, 2): ["on the right", "on the right side"],
        (2, 0): ["in the bottom left corner", "at the bottom left", "in the bottom-left"],
        (2, 1): ["at the bottom", "at the bottom of the image"],
        (2, 2): ["in the bottom right corner", "at the bottom right", "in the bottom-right"],
    },
    "closest": ["the closest {obj}", "the nearest {obj}", "the {obj} closest to you"],
    "farthest": ["the farthest {obj}", "the {obj} farthest from you"],
    "largest": ["the biggest {obj}", "the largest {obj}"],
    "avoid_grass": ["avoid the grass", "stay off the grass", "don't drive on the grass",
                    "do not cross the grass"],
    "paved_only": ["stay on paved paths", "only drive on paved ground", "keep to the paved area",
                   "stay on the pavement"],
}

UNSEEN = {
    "goal": ["Make your way over to {ref}", "Your destination is {ref}",
             "Take the robot next to {ref}", "Proceed towards {ref}",
             "Bring the robot close to {ref}"],
    "region": {
        (0, 0): ["in the upper left part", "up in the left corner"],
        (0, 1): ["in the upper part", "near the top edge"],
        (0, 2): ["in the upper right part", "up in the right corner"],
        (1, 0): ["on the left-hand side", "along the left edge"],
        (1, 1): ["in the central area", "right in the middle of the scene"],
        (1, 2): ["on the right-hand side", "along the right edge"],
        (2, 0): ["in the lower left part", "down in the left corner"],
        (2, 1): ["in the lower part", "near the bottom edge"],
        (2, 2): ["in the lower right part", "down in the right corner"],
    },
    "closest": ["the {obj} nearest to the robot", "the {obj} at the shortest distance"],
    "farthest": ["the most distant {obj}", "the {obj} furthest away"],
    "largest": ["the {obj} with the largest footprint", "the widest {obj}"],
    "avoid_grass": ["keep off the lawn", "the grass is off limits", "never touch the grass"],
    "paved_only": ["stick to the paved surface", "do not leave the paved ground",
                   "never leave the asphalt"],
}


def capitalize(s):
    return s[0].upper() + s[1:]


def referring_expression(spec, rng, bank):
    obj = rng.choice(OBJECT_WORDS[spec["landmark"]])
    kind = spec["kind"]
    if kind == "unique":
        return f"the {obj}"
    if kind == "region":
        return f"the {obj} {rng.choice(bank['region'][tuple(spec['region'])])}"
    return rng.choice(bank[kind]).format(obj=obj)


def render_instruction(spec, rng, unseen=False):
    bank = UNSEEN if unseen else TRAIN
    goal = rng.choice(bank["goal"]).format(ref=referring_expression(spec, rng, bank))
    if spec["constraint"] is None:
        return goal + "."
    cons = rng.choice(bank[spec["constraint"]])
    form = rng.integers(3)
    if form == 0:
        return f"{goal}, {cons}."
    if form == 1:
        return f"{goal}. {capitalize(cons)}."
    return f"{capitalize(cons)} and {goal[0].lower() + goal[1:]}."
