# Inherently dynamic protocol bridges that map a runtime tag/AST node onto >2
# distinct singleton types (a 5-way KMS trait enum and TermInterface's operator
# dispatch). Kept outside the `@stable` block so the rest of the package stays
# strictly checked by DispatchDoctor in error mode without stability exemptions.

@inline function kms_statistics(tag::FieldKindTag.T)
    if tag === FieldKindTag.Boson ||
        tag === FieldKindTag.RealBoson ||
        tag === FieldKindTag.Ghost
        return PeriodicKMS()
    elseif tag === FieldKindTag.Fermion || tag === FieldKindTag.Majorana
        return AntiperiodicKMS()
    elseif tag === FieldKindTag.PopovFedotov
        return TwistedKMS(1 // 2)
    elseif tag === FieldKindTag.MSR
        return ClassicalFDT()
    else
        return NoKMS()
    end
end

kms_statistics(f::FieldFamily) = kms_statistics(f.kind)

function TermInterface.operation(e::QExpr)
    length(e) > 1 && return (+)
    mono, w = e.terms[1]
    fk, c = w.terms[1]
    n_factors =
        (isone(c) ? 0 : 1) +
        length(fk.cfields) +
        length(fk.kernels) +
        length(fk.tensors) +
        length(mono.fields)
    if n_factors == 1
        if length(mono.fields) == 1 && TermInterface.iscall(mono.fields[1])
            return TermInterface.operation(mono.fields[1])
        elseif length(fk.tensors) == 1 && TermInterface.iscall(fk.tensors[1])
            return TermInterface.operation(fk.tensors[1])
        end
    end
    return (*)
end
