#import <CoreGraphics/CoreGraphics.h>
#import <CoreImage/CoreImage.h>
#import <Foundation/Foundation.h>
#import <Vision/Vision.h>

static int fail(NSString *message) {
    fprintf(stderr, "error: %s\n", message.UTF8String);
    return 1;
}
int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc < 3) {
            return fail(@"usage: apple_foreground_mask INPUT OUTPUT [INSTANCE ...]");
        }
        if (@available(macOS 14.0, *)) {
            NSURL *input = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
            NSURL *output = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]];
            VNGenerateForegroundInstanceMaskRequest *request =
                [[VNGenerateForegroundInstanceMaskRequest alloc] init];
            VNImageRequestHandler *handler =
                [[VNImageRequestHandler alloc] initWithURL:input options:@{}];
            NSError *error = nil;
            if (![handler performRequests:@[request] error:&error]) {
                return fail(error.localizedDescription);
            }
            VNInstanceMaskObservation *observation =
                (VNInstanceMaskObservation *)request.results.firstObject;
            if (observation == nil) {
                return fail(@"Apple Vision returned no foreground-mask observation");
            }

            NSMutableIndexSet *instances = [NSMutableIndexSet indexSet];
            for (int index = 3; index < argc; index++) {
                NSInteger value = [[NSString stringWithUTF8String:argv[index]] integerValue];
                if (value > 0) {
                    [instances addIndex:(NSUInteger)value];
                }
            }
            if (instances.count == 0) {
                [instances addIndexes:observation.allInstances];
            }
            if (instances.count == 0) {
                return fail(@"No foreground instances were detected");
            }

            CVPixelBufferRef buffer = [observation
                generateScaledMaskForImageForInstances:instances
                fromRequestHandler:handler
                error:&error];
            if (buffer == NULL) {
                return fail(error.localizedDescription);
            }
            CIImage *image = [CIImage imageWithCVPixelBuffer:buffer];
            CIContext *context = [CIContext contextWithOptions:@{
                kCIContextCacheIntermediates: @NO
            }];
            CGColorSpaceRef colorSpace = CGColorSpaceCreateWithName(kCGColorSpaceLinearGray);
            if (colorSpace == NULL) {
                CFRelease(buffer);
                return fail(@"Could not create a grayscale color space");
            }
            BOOL wrote = [context
                writePNGRepresentationOfImage:image
                toURL:output
                format:kCIFormatL8
                colorSpace:colorSpace
                options:@{}
                error:&error];
            CGColorSpaceRelease(colorSpace);
            CFRelease(buffer);
            if (!wrote) {
                return fail(error.localizedDescription);
            }
            printf("instances: %s\n", observation.allInstances.description.UTF8String);
            printf("%s\n", output.path.UTF8String);
            return 0;
        }
        return fail(@"Apple foreground instance masks require macOS 14 or later");
    }
}
