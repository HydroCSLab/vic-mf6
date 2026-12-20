from vicmf6.vic.global_file import render_directives


def test_cesm_global_replaces_output_directory_and_omits_external_clock():
    lines = ["STARTYEAR 1900", "RESULT_DIR old", "OUTFILE fluxes"]
    rendered = render_directives(lines, {"RESULT_DIR": "new"}, omit=("STARTYEAR",))
    assert [line.split() for line in rendered.splitlines()] == [
        ["OUTFILE", "fluxes"],
        ["RESULT_DIR", "new"],
    ]
