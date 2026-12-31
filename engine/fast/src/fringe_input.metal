        ushort4 main=rotate ? v.yxwz : v;
        if (PREPARE && plan) {
            // One extra BF16 pair per lane suffices. For fr<4 this is
            // the low edge (D0), for fr>=4 the high edge (D3).
            FRINGE[(block*4+chunk)*32+l]=as_type<uint>(fr<4 ? main.xy : main.zw);
            if (fr<4) {
                main.x=0;
                if (plan>=254u) main.y=0;
            } else {
                main.z=0;
                if (plan>=254u) main.w=0;
            }
        }
        packed[side]=as_type<uint2>(main);
