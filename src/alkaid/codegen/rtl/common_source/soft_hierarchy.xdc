set_property -quiet KEEP_HIERARCHY SOFT [get_cells -quiet -hierarchical -filter {REF_NAME =~ *_ternary_sum* && NAME =~ */adder}]
