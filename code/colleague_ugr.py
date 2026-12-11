"""Model-3 activation contrasts for the two-visit UGR COPE export."""
from copy import deepcopy


def ugr_spec(base):
    """Extend the paper's UGR subset to every contrast in the fitted decision model."""
    spec = deepcopy(base.contrasts['ugr'])
    # The upstream rf1-sra-ugr activation template (0a671556) has 11 EVs.
    # Its first eight contrasts select the corresponding single condition EV.
    titles = spec['ev_titles']
    titles.update({9: 'rt_constant', 10: 'rt_pmod', 11: 'miss'})
    copes = spec['copes']
    for k in range(1, 9):
        copes[k] = {'name': titles[k], 'weights': {k: 1.0}}

    # COPEs 13 and 14 (nonsocial and social offer slopes) are already defined
    # in the paper configuration. Preserve FSL's original scaling and labels.
    additional = {
        9: ('endowment high > low (constant)', {1: 1, 3: -1, 5: 1, 7: -1}),
        10: ('social > nonsocial (constant)', {1: -1, 3: -1, 5: 1, 7: 1}),
        11: ('offer (un)fairness (pmod)', {2: 1, 4: 1, 6: 1, 8: 1}),
        12: ('social > nonsocial  (pmod)', {2: -1, 4: -1, 6: 1, 8: 1}),
        15: ('high > low (pmod)', {2: 1, 4: -1, 6: 1, 8: -1}),
        16: ('nonsocial high > nonsocial low (pmod)', {2: 1, 4: -1}),
        17: ('social high > social low (pmod)', {6: 1, 8: -1}),
    }
    for k, (name, weights) in additional.items():
        copes[k] = {'name': name, 'weights': weights}
    spec['copes'] = dict(sorted(copes.items()))
    return spec
